"""
Stage 6 persistent recommendation caching, SHA-256 input fingerprinting,
cache validation, and per-sample concurrency manager.

Reuses ml/gemini_advisor.py, ml/diagnosis_engine.py, ml/shap_explainer.py,
ml/knowledge_retriever.py, ml/model_loader.py, and backend/database.py
without duplicating ML, SHAP, diagnosis, or knowledge validation logic.

Single-worker note: _SAMPLE_LOCKS coordinates concurrent POST requests for the
same Sample_ID inside a single Uvicorn worker process cleanly without blocking
unrelated samples or holding MySQL transactions open across Gemini calls.
"""

import copy
from datetime import date, datetime
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import threading

from backend.database import (
    CLASS_LABELS,
    CLASS_MAPPING_VERIFIED,
    MODERATE_THRESHOLD,
    SAFE_THRESHOLD,
    RuntimeResourceMismatchError,
    atomic_verify_and_upsert_recommendation_cache,
    get_recommendation_cache,
    get_sample_by_id,
    is_complete_prediction_record,
    is_valid_probability,
    upsert_recommendation_cache,
)
from ml.diagnosis_engine import (
    SUPPORTED_INTENDED_USES,
    diagnose_water_sample,
)
from ml.gemini_advisor import (
    DEFAULT_TIMEOUT_SECONDS,
    GEMINI_GENERATION_SETTINGS,
    PROMPT_VERSION,
    SCHEMA_VERSION,
    VALIDATION_VERSION,
    build_violation_table_rows,
    generate_recommendation_for_sample,
    get_gemini_config,
    resolve_sample_prediction,
    validate_cached_ai_recommendations,
)
from ml.knowledge_retriever import (
    EXPECTED_16_PARAMETERS,
    RETRIEVER_LOGIC_VERSION,
    get_cached_knowledge_base,
    retrieve_knowledge_for_sample,
)
from ml.model_loader import (
    EXPECTED_FEATURE_NAMES,
    NUMERIC_FEATURE_TO_DB_COLUMN,
    SOURCE_ENCODING,
    VALID_COLOR_VALUES,
    compute_file_sha256,
    resolve_model_path,
)
from ml.prediction_service import verify_loaded_model_consistency
from ml.shap_explainer import (
    ADDITIVITY_TOLERANCE,
    SHAP_CONFIG_VERSION,
    verify_shap_explainer_model_association,
    verify_shap_standards_consistency,
)

PREDICTION_PREPROCESSING_VERSION = "2026-12-stage9c-no-scaler-v1"

# Per-sample locks prevent duplicate simultaneous Gemini generations for one Sample_ID
# without serializing unrelated samples. Safe for single-worker FastAPI deployment.
_SAMPLE_LOCKS_GUARD = threading.Lock()
_SAMPLE_LOCKS = {}

# Stat-keyed file SHA-256 cache avoids re-hashing the ~50MB Random Forest PKL on cache hits
# while invalidating immediately on any file size or mtime_ns change.
_FILE_HASH_LOCK = threading.Lock()
_FILE_HASH_CACHE = {}


class CacheValidationError(Exception):
    """Raised internally when a stored recommendation cache row is stale or invalid."""

    def __init__(self, reason_code, message):
        super().__init__(message)
        self.reason_code = reason_code
        self.message = message


class InvalidSampleStateError(ValueError):
    """Raised when a database sample record has invalid measurements for prediction."""


def get_sample_lock(sample_id):
    """Return the dedicated threading.Lock for one Sample_ID."""
    key = int(sample_id)
    with _SAMPLE_LOCKS_GUARD:
        lock = _SAMPLE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _SAMPLE_LOCKS[key] = lock
        return lock


def _get_file_sha256_cached(file_path):
    """Compute file SHA-256, caching strictly by (resolved_path, st_size, st_mtime_ns)."""
    resolved = Path(file_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Required versioned artifact not found: {resolved}")
    stat = resolved.stat()
    cache_key = (str(resolved), int(stat.st_size), int(stat.st_mtime_ns))

    with _FILE_HASH_LOCK:
        cached = _FILE_HASH_CACHE.get(cache_key)
        if cached is not None:
            return cached

    digest = compute_file_sha256(resolved)
    with _FILE_HASH_LOCK:
        _FILE_HASH_CACHE[cache_key] = digest
    return digest


def _normalize_exact_number(value):
    """Convert MySQL numeric types to exact finite Python float/int without lossy rounding."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return int(value)
    if isinstance(value, Decimal):
        numeric = float(value)
    else:
        numeric = float(value)
    if not math.isfinite(numeric):
        raise InvalidSampleStateError(f"Non-finite numeric value encountered: {value!r}")
    return numeric


def _to_iso_date(value):
    """Normalize DATE/DATETIME/str cleanly to ISO YYYY-MM-DD."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def _format_datetime_iso(value):
    """Format DB DATETIME values consistently as ISO-8601 strings."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat(timespec="seconds")
    return str(value)


def _validate_sample_id_and_use(sample_id, intended_use):
    """Validate positive Sample_ID and supported intended-use profile."""
    if isinstance(sample_id, bool) or not isinstance(sample_id, int) or sample_id <= 0:
        raise ValueError("sample_id must be a positive integer.")
    cleaned_use = (intended_use or "drinking_water").strip()
    if cleaned_use not in SUPPORTED_INTENDED_USES:
        raise ValueError(
            f"Unsupported intended_use {cleaned_use!r}. Supported: {', '.join(SUPPORTED_INTENDED_USES)}"
        )
    return cleaned_use


def extract_sample_db_snapshot(sample_row):
    """
    Build an immutable, JSON-free DB comparison snapshot for atomic FOR UPDATE verification.

    Captures only persisted water_quality_samples fields so atomic transaction verification
    performs zero ML inference, zero SHAP, and zero file hashing under lock.
    """
    if sample_row is None:
        return None
    params = {}
    for feat_name in EXPECTED_16_PARAMETERS:
        db_col = NUMERIC_FEATURE_TO_DB_COLUMN[feat_name]
        params[feat_name] = _normalize_exact_number(sample_row.get(db_col))
    return {
        "Sample_ID": int(sample_row["Sample_ID"]),
        "district_id": (
            int(sample_row["district_id"])
            if sample_row.get("district_id") is not None
            else None
        ),
        "district_name": sample_row.get("district_name"),
        "Water_Body_Name": sample_row.get("Water_Body_Name"),
        "Source": sample_row.get("Source"),
        "Sample_Date": _to_iso_date(sample_row.get("Sample_Date")),
        "parameters_16": params,
        "Target": (
            int(sample_row["Target"]) if sample_row.get("Target") is not None else None
        ),
        "Probability_Safe": _normalize_exact_number(sample_row.get("Probability_Safe")),
        "Prediction_Status": sample_row.get("Prediction_Status"),
    }


def collect_runtime_version_metadata(intended_use="drinking_water", gemini_model=None):
    """
    Gather authoritative in-memory verified model, standards, KB, SHAP, prompt,
    schema, and Gemini config metadata. Fails closed via RuntimeResourceMismatchError
    if any loaded runtime object diverges from disk files.
    """
    loaded_model_sha = verify_loaded_model_consistency()
    verify_shap_standards_consistency()

    kb_bundle = get_cached_knowledge_base()
    standards_cfg = kb_bundle["standards"]
    treatment_kb = kb_bundle["treatment"]
    utilization_kb = kb_bundle["utilization"]
    fps = kb_bundle["fingerprints"]

    gemini_cfg = get_gemini_config()
    resolved_gemini_model = (gemini_model or "").strip() or gemini_cfg["model"]

    model_sha256 = (
        loaded_model_sha
        if loaded_model_sha is not None
        else _get_file_sha256_cached(resolve_model_path())
    )
    verify_shap_explainer_model_association(expected_model_sha256=model_sha256)

    standards_sha256 = fps["standards_sha256"]
    treatment_sha256 = fps["treatment_sha256"]
    utilization_sha256 = fps["utilization_sha256"]

    return {
        "intended_use": intended_use,
        "model_version": model_sha256,
        "preprocessing_config": {
            "version": PREDICTION_PREPROCESSING_VERSION,
            "expected_feature_names": list(EXPECTED_FEATURE_NAMES),
            "source_encoding": {k: list(v) for k, v in sorted(SOURCE_ENCODING.items())},
            "valid_color_values": sorted(VALID_COLOR_VALUES),
        },
        "classification_config": {
            "class_mapping_verified": bool(CLASS_MAPPING_VERIFIED),
            "class_labels": {str(k): v for k, v in sorted(CLASS_LABELS.items())},
            "safe_threshold": SAFE_THRESHOLD,
            "moderate_threshold": MODERATE_THRESHOLD,
        },
        "standards_version": standards_cfg["standards_version"],
        "standards_content_sha256": standards_sha256,
        "treatment_knowledge_version": treatment_kb["knowledge_base_version"],
        "treatment_content_sha256": treatment_sha256,
        "utilization_knowledge_version": utilization_kb["knowledge_base_version"],
        "utilization_content_sha256": utilization_sha256,
        "retriever_logic_version": RETRIEVER_LOGIC_VERSION,
        "shap_config_version": SHAP_CONFIG_VERSION,
        "shap_settings": {
            "feature_perturbation": "tree_path_dependent",
            "model_output": "raw",
            "additivity_tolerance": ADDITIVITY_TOLERANCE,
        },
        "schema_version": SCHEMA_VERSION,
        "validation_version": VALIDATION_VERSION,
        "prompt_version": PROMPT_VERSION,
        "gemini_model": resolved_gemini_model,
        "gemini_generation_settings": dict(GEMINI_GENERATION_SETTINGS),
    }


def build_recommendation_fingerprint_payload(
    raw_sample,
    resolved_sample,
    prediction_source,
    diagnosis_result,
    runtime_meta,
):
    """
    Construct the canonical deterministic dict hashed into input_fingerprint (SHA-256).

    Excludes secrets, credentials, timestamps, random values, request IDs, and API latency.
    Preserves exact measurement and probability precision without lossy rounding.
    """
    parameters_exact = {}
    for feat_name in EXPECTED_16_PARAMETERS:
        db_col = NUMERIC_FEATURE_TO_DB_COLUMN[feat_name]
        parameters_exact[feat_name] = _normalize_exact_number(raw_sample.get(db_col))

    if not is_valid_probability(resolved_sample.get("Probability_Safe")):
        raise InvalidSampleStateError("Resolved Probability_Safe is missing or invalid.")

    return {
        "sample_identity": {
            "sample_id": int(raw_sample["Sample_ID"]),
            "district_id": (
                int(raw_sample["district_id"])
                if raw_sample.get("district_id") is not None
                else None
            ),
            "district_name": raw_sample.get("district_name"),
            "water_body_name": raw_sample.get("Water_Body_Name"),
            "source": raw_sample.get("Source"),
            "sample_date": _to_iso_date(raw_sample.get("Sample_Date")),
        },
        "parameters_16": parameters_exact,
        "recorded_prediction_state": {
            "target": (
                int(raw_sample["Target"])
                if raw_sample.get("Target") is not None
                else None
            ),
            "probability_safe": _normalize_exact_number(
                raw_sample.get("Probability_Safe")
            ),
            "prediction_status": raw_sample.get("Prediction_Status"),
        },
        "resolved_prediction_state": {
            "target": int(resolved_sample["Target"]),
            # Stored MySQL probabilities are hashed verbatim; in-memory RF tree averaging
            # has ~1e-17 OpenMP float-summation jitter across threads, so normalize to 12 d.p.
            "probability_safe": (
                round(float(resolved_sample["Probability_Safe"]), 12)
                if prediction_source == "in_memory_random_forest_inference"
                else float(resolved_sample["Probability_Safe"])
            ),
            "prediction_status": resolved_sample.get("Prediction_Status"),
            "prediction_source": prediction_source,
        },
        "diagnosis_routing": {
            "intended_use": runtime_meta["intended_use"],
            "original_ml_category": diagnosis_result["ml_category"],
            "effective_recommendation_mode": diagnosis_result[
                "effective_recommendation_mode"
            ],
        },
        "runtime_versions_and_config": {
            "model_version": runtime_meta["model_version"],
            "preprocessing_config": runtime_meta["preprocessing_config"],
            "classification_config": runtime_meta["classification_config"],
            "standards_version": runtime_meta["standards_version"],
            "standards_content_sha256": runtime_meta["standards_content_sha256"],
            "treatment_knowledge_version": runtime_meta["treatment_knowledge_version"],
            "treatment_content_sha256": runtime_meta["treatment_content_sha256"],
            "utilization_knowledge_version": runtime_meta[
                "utilization_knowledge_version"
            ],
            "utilization_content_sha256": runtime_meta["utilization_content_sha256"],
            "retriever_logic_version": runtime_meta["retriever_logic_version"],
            "shap_config_version": runtime_meta["shap_config_version"],
            "shap_settings": runtime_meta["shap_settings"],
            "schema_version": runtime_meta["schema_version"],
            "validation_version": runtime_meta["validation_version"],
            "prompt_version": runtime_meta["prompt_version"],
            "gemini_model": runtime_meta["gemini_model"],
            "gemini_generation_settings": runtime_meta["gemini_generation_settings"],
        },
    }


def compute_recommendation_fingerprint(
    raw_sample,
    resolved_sample,
    prediction_source,
    diagnosis_result,
    runtime_meta,
):
    """Return lowercase 64-char SHA-256 hex digest of deterministic canonical JSON inputs."""
    payload = build_recommendation_fingerprint_payload(
        raw_sample=raw_sample,
        resolved_sample=resolved_sample,
        prediction_source=prediction_source,
        diagnosis_result=diagnosis_result,
        runtime_meta=runtime_meta,
    )
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def sanitize_recommendation_for_stakeholder(envelope, sample=None, intended_use=None):
    """
    Return a clean stakeholder-facing recommendation dictionary.

    Explicitly omits internal SHAP values ('shap_internal_summary'), raw Gemini prompt/
    response payloads ('raw_llm_response'), transient request metadata ('cache_hit'),
    and any internal stack traces or provider error dumps.
    """
    clean = copy.deepcopy(envelope)
    clean.pop("shap_internal_summary", None)
    clean.pop("raw_llm_response", None)
    clean.pop("cache_hit", None)

    if sample is not None:
        clean["district_id"] = (
            int(sample["district_id"]) if sample.get("district_id") is not None else None
        )
        clean["district_name"] = sample.get("district_name")
        clean["water_body_name"] = sample.get("Water_Body_Name")
        clean["sample_date"] = _to_iso_date(sample.get("Sample_Date"))

    if intended_use is not None:
        clean["intended_use"] = intended_use

    if isinstance(clean.get("error"), dict):
        clean["error"] = {
            "code": str(clean["error"].get("code") or "recommendation_unavailable"),
            "message": str(
                clean["error"].get("message")
                or "AI recommendations are currently unavailable."
            ),
        }

    return clean


def _parse_cached_json(raw_json_value):
    """Parse MySQL JSON column whether returned as str, bytes, or dict."""
    if isinstance(raw_json_value, dict):
        return copy.deepcopy(raw_json_value)
    if isinstance(raw_json_value, (bytes, bytearray)):
        raw_json_value = raw_json_value.decode("utf-8")
    if isinstance(raw_json_value, str):
        parsed = json.loads(raw_json_value)
        if not isinstance(parsed, dict):
            raise CacheValidationError("malformed_json", "Cached recommendation JSON is not an object.")
        return parsed
    raise CacheValidationError("malformed_json", "Unsupported cached recommendation_json type.")


def validate_cached_entry(
    cached_row,
    raw_sample,
    resolved_sample,
    prediction_source,
    intended_use,
    runtime_meta,
    diagnosis_result=None,
    retrieved_kb=None,
):
    """
    Validate stored cache metadata, SHA-256 fingerprint, envelope integrity, and KB grounding.

    Executes without calling Gemini or SHAP. Raises CacheValidationError on any mismatch
    or safety/grounding violation so stale or tampered entries are never returned.
    """
    if not cached_row:
        raise CacheValidationError("cache_miss", "No cached recommendation exists.")

    version_checks = (
        ("model_version", runtime_meta["model_version"]),
        ("standards_version", runtime_meta["standards_version"]),
        (
            "treatment_knowledge_version",
            runtime_meta["treatment_knowledge_version"],
        ),
        (
            "utilization_knowledge_version",
            runtime_meta["utilization_knowledge_version"],
        ),
        ("retriever_logic_version", runtime_meta["retriever_logic_version"]),
        ("shap_config_version", runtime_meta["shap_config_version"]),
        ("schema_version", runtime_meta["schema_version"]),
        ("prompt_version", runtime_meta["prompt_version"]),
        ("gemini_model", runtime_meta["gemini_model"]),
    )
    for col_name, expected_val in version_checks:
        if cached_row.get(col_name) != expected_val:
            raise CacheValidationError(
                "version_mismatch",
                f"Cached {col_name} ({cached_row.get(col_name)!r}) differs from active ({expected_val!r}).",
            )

    active_diagnosis = (
        diagnosis_result
        if diagnosis_result is not None
        else diagnose_water_sample(resolved_sample, intended_use=intended_use)
    )
    expected_fp = compute_recommendation_fingerprint(
        raw_sample=raw_sample,
        resolved_sample=resolved_sample,
        prediction_source=prediction_source,
        diagnosis_result=active_diagnosis,
        runtime_meta=runtime_meta,
    )
    if cached_row.get("input_fingerprint") != expected_fp:
        raise CacheValidationError(
            "fingerprint_mismatch",
            "Cached input_fingerprint does not match current sample, prediction, or knowledge-base state.",
        )

    if cached_row.get("original_ml_category") != active_diagnosis["ml_category"]:
        raise CacheValidationError("ml_category_mismatch", "Cached ML category mismatch.")
    if (
        cached_row.get("effective_recommendation_mode")
        != active_diagnosis["effective_recommendation_mode"]
    ):
        raise CacheValidationError("mode_mismatch", "Cached recommendation mode mismatch.")

    try:
        envelope = _parse_cached_json(cached_row.get("recommendation_json"))
    except CacheValidationError:
        raise
    except Exception as exc:
        raise CacheValidationError("malformed_json", f"Corrupted cached JSON: {exc}") from exc

    if envelope.get("status") != "generated":
        raise CacheValidationError("non_generated_cache", "Cached envelope is not a successful generation.")
    if envelope.get("sample_id") != int(raw_sample["Sample_ID"]):
        raise CacheValidationError("sample_id_mismatch", "Cached envelope sample_id mismatch.")
    if envelope.get("schema_version") != runtime_meta["schema_version"]:
        raise CacheValidationError("schema_version_mismatch", "Cached envelope schema_version mismatch.")
    if envelope.get("original_ml_category") != active_diagnosis["ml_category"]:
        raise CacheValidationError("envelope_category_mismatch", "Cached envelope ML category mismatch.")
    if (
        envelope.get("effective_recommendation_mode")
        != active_diagnosis["effective_recommendation_mode"]
    ):
        raise CacheValidationError("envelope_mode_mismatch", "Cached envelope mode mismatch.")

    expected_rows = build_violation_table_rows(active_diagnosis)
    if envelope.get("violation_table_rows") != expected_rows:
        raise CacheValidationError(
            "violation_table_mismatch",
            "Cached violation_table_rows no longer match deterministic diagnosis.",
        )

    active_kb = (
        retrieved_kb
        if retrieved_kb is not None
        else retrieve_knowledge_for_sample(
            resolved_sample, active_diagnosis, shap_explanation=None
        )
    )
    try:
        validate_cached_ai_recommendations(
            envelope.get("ai_recommendations"),
            active_kb,
            active_diagnosis,
        )
    except Exception as exc:
        raise CacheValidationError(
            "invalid_cached_recommendations",
            f"Cached recommendations failed KB/grounding validation: {exc}",
        ) from exc

    return envelope, expected_fp


def get_cached_recommendation_status(
    sample_id,
    *,
    intended_use="drinking_water",
    gemini_model=None,
):
    """
    Strictly read-only cache lookup for GET /api/samples/{sample_id}/recommendations.

    Never invokes Gemini, never invokes SHAP, never runs ML inference on pending
    samples, and never modifies MySQL data or cache timestamps.
    """
    cleaned_use = _validate_sample_id_and_use(sample_id, intended_use)
    raw_sample = get_sample_by_id(sample_id)
    if raw_sample is None:
        return {
            "sample_id": int(sample_id),
            "status": "sample_not_found",
            "cache_hit": False,
            "recommendation": None,
        }

    cached_row = get_recommendation_cache(sample_id)

    # Pending or incomplete MySQL prediction rows cannot be verified without running ML inference.
    if not is_complete_prediction_record(raw_sample):
        if cached_row is not None:
            return {
                "sample_id": int(sample_id),
                "status": "cache_revalidation_required",
                "cache_hit": False,
                "generated_at": _format_datetime_iso(cached_row.get("generated_at")),
                "message": (
                    "Sample prediction is pending or incomplete in MySQL; GET does not run ML "
                    "inference to verify cache validity. Trigger POST to validate or regenerate."
                ),
                "recommendation": None,
            }
        return {
            "sample_id": int(sample_id),
            "status": "recommendation_not_generated",
            "cache_hit": False,
            "recommendation": None,
        }

    if cached_row is None:
        return {
            "sample_id": int(sample_id),
            "status": "recommendation_not_generated",
            "cache_hit": False,
            "recommendation": None,
        }

    resolved_sample = dict(raw_sample)
    try:
        runtime_meta = collect_runtime_version_metadata(
            intended_use=cleaned_use,
            gemini_model=gemini_model,
        )
    except RuntimeResourceMismatchError as exc:
        return {
            "sample_id": int(sample_id),
            "status": "resource_version_mismatch",
            "restart_required": True,
            "cache_hit": False,
            "message": str(exc),
            "recommendation": None,
        }

    try:
        envelope, _ = validate_cached_entry(
            cached_row=cached_row,
            raw_sample=raw_sample,
            resolved_sample=resolved_sample,
            prediction_source="stored_mysql_prediction",
            intended_use=cleaned_use,
            runtime_meta=runtime_meta,
        )
    except InvalidSampleStateError as exc:
        return {
            "sample_id": int(sample_id),
            "status": "invalid_sample_state",
            "cache_hit": False,
            "message": str(exc),
            "recommendation": None,
        }
    except CacheValidationError as exc:
        return {
            "sample_id": int(sample_id),
            "status": "stale_cache",
            "cache_hit": False,
            "generated_at": _format_datetime_iso(cached_row.get("generated_at")),
            "stale_reason": exc.reason_code,
            "message": exc.message,
            "recommendation": None,
        }

    return {
        "sample_id": int(sample_id),
        "status": "generated",
        "cache_hit": True,
        "generated_at": _format_datetime_iso(cached_row.get("generated_at")),
        "recommendation": sanitize_recommendation_for_stakeholder(
            envelope, sample=raw_sample, intended_use=cleaned_use
        ),
    }


def get_or_generate_recommendation(
    sample_id,
    *,
    intended_use="drinking_water",
    model_bundle=None,
    client=None,
    gemini_model=None,
    timeout_seconds=DEFAULT_TIMEOUT_SECONDS,
    _before_upsert_hook=None,
    _before_lock_hook=None,
):
    """
    Cache-first explicit recommendation handler for POST /api/samples/{sample_id}/recommendations.

    Synchronizes concurrent requests per Sample_ID, verifies consistent runtime model/KB
    resources, returns valid cached entries immediately with zero Gemini/SHAP calls,
    keeps DB transactions closed during Gemini calls, and atomically locks/verifies the
    sample via SELECT ... FOR UPDATE before committing to recommendation_cache.
    """
    cleaned_use = _validate_sample_id_and_use(sample_id, intended_use)
    sample_lock = get_sample_lock(sample_id)

    with sample_lock:
        raw_sample = get_sample_by_id(sample_id)
        if raw_sample is None:
            return {
                "sample_id": int(sample_id),
                "status": "sample_not_found",
                "cache_hit": False,
                "recommendation": None,
            }

        try:
            runtime_meta = collect_runtime_version_metadata(
                intended_use=cleaned_use,
                gemini_model=gemini_model,
            )
            if model_bundle is not None:
                verify_loaded_model_consistency(model_bundle)
            expected_db_snapshot = extract_sample_db_snapshot(raw_sample)
            resolved_sample, prediction_source, active_bundle = resolve_sample_prediction(
                raw_sample, model_bundle=model_bundle
            )
            kb_bundle = get_cached_knowledge_base()
            diagnosis_before = diagnose_water_sample(
                resolved_sample,
                intended_use=cleaned_use,
                standards_config=kb_bundle["standards"],
            )
            fingerprint_before = compute_recommendation_fingerprint(
                raw_sample=raw_sample,
                resolved_sample=resolved_sample,
                prediction_source=prediction_source,
                diagnosis_result=diagnosis_before,
                runtime_meta=runtime_meta,
            )
        except RuntimeResourceMismatchError as exc:
            return {
                "sample_id": int(sample_id),
                "status": "resource_version_mismatch",
                "restart_required": True,
                "cache_hit": False,
                "message": str(exc),
                "recommendation": None,
            }
        except InvalidSampleStateError as exc:
            return {
                "sample_id": int(sample_id),
                "status": "invalid_sample_state",
                "cache_hit": False,
                "message": str(exc),
                "recommendation": None,
            }
        except ValueError as exc:
            raise InvalidSampleStateError(
                f"Sample_ID={sample_id} has invalid feature/prediction values: {exc}"
            ) from exc

        # Re-check cache after acquiring per-sample lock (co-schedules concurrent bursts).
        cached_row = get_recommendation_cache(sample_id)
        if cached_row is not None:
            try:
                envelope, _ = validate_cached_entry(
                    cached_row=cached_row,
                    raw_sample=raw_sample,
                    resolved_sample=resolved_sample,
                    prediction_source=prediction_source,
                    intended_use=cleaned_use,
                    runtime_meta=runtime_meta,
                    diagnosis_result=diagnosis_before,
                )
                return {
                    "sample_id": int(sample_id),
                    "status": "generated",
                    "cache_hit": True,
                    "generated_at": _format_datetime_iso(cached_row.get("generated_at")),
                    "recommendation": sanitize_recommendation_for_stakeholder(
                        envelope, sample=raw_sample, intended_use=cleaned_use
                    ),
                }
            except CacheValidationError:
                pass

        # Cache miss or stale entry: generate without any open database transaction.
        try:
            envelope = generate_recommendation_for_sample(
                raw_sample,
                intended_use=cleaned_use,
                model_bundle=active_bundle,
                client=client,
                gemini_model=runtime_meta["gemini_model"],
                timeout_seconds=timeout_seconds,
            )
        except RuntimeResourceMismatchError as exc:
            return {
                "sample_id": int(sample_id),
                "status": "resource_version_mismatch",
                "restart_required": True,
                "cache_hit": False,
                "message": str(exc),
                "recommendation": None,
            }

        if _before_upsert_hook is not None:
            _before_upsert_hook(sample_id)

        if envelope.get("status") != "generated":
            err = envelope.get("error") or {}
            return {
                "sample_id": int(sample_id),
                "status": "recommendation_unavailable",
                "cache_hit": False,
                "generated_at": None,
                "error_code": err.get("code") or "recommendation_unavailable",
                "message": (
                    "AI recommendations could not be generated at this time. Returning "
                    "verified model probabilities, parameter violations, and safety requirements."
                ),
                "recommendation": sanitize_recommendation_for_stakeholder(
                    envelope, sample=raw_sample, intended_use=cleaned_use
                ),
            }

        # Verify runtime resources did not diverge during Gemini execution BEFORE opening DB lock.
        try:
            runtime_meta_after = collect_runtime_version_metadata(
                intended_use=cleaned_use,
                gemini_model=gemini_model,
            )
            if active_bundle is not None:
                verify_loaded_model_consistency(active_bundle)
        except RuntimeResourceMismatchError as exc:
            return {
                "sample_id": int(sample_id),
                "status": "resource_version_mismatch",
                "restart_required": True,
                "cache_hit": False,
                "message": str(exc),
                "recommendation": None,
            }

        if runtime_meta_after != runtime_meta:
            return {
                "sample_id": int(sample_id),
                "status": "resource_version_mismatch",
                "restart_required": True,
                "cache_hit": False,
                "message": (
                    "Runtime model, knowledge base, or Gemini configuration changed during "
                    "recommendation generation. Result discarded without caching."
                ),
                "recommendation": None,
            }

        # Prepare immutable envelope & cache payload BEFORE entering the short FOR UPDATE TX.
        persistent_envelope = copy.deepcopy(envelope)
        persistent_envelope["district_id"] = (
            int(raw_sample["district_id"])
            if raw_sample.get("district_id") is not None
            else None
        )
        persistent_envelope["district_name"] = raw_sample.get("district_name")
        persistent_envelope["water_body_name"] = raw_sample.get("Water_Body_Name")
        persistent_envelope["sample_date"] = _to_iso_date(raw_sample.get("Sample_Date"))
        persistent_envelope["intended_use"] = cleaned_use
        persistent_envelope["shap_config_version"] = runtime_meta["shap_config_version"]
        persistent_envelope["validation_version"] = runtime_meta["validation_version"]
        persistent_envelope["prompt_version"] = runtime_meta["prompt_version"]

        cache_record = {
            "sample_id": int(sample_id),
            "input_fingerprint": fingerprint_before,
            "original_ml_category": persistent_envelope["original_ml_category"],
            "effective_recommendation_mode": persistent_envelope[
                "effective_recommendation_mode"
            ],
            "model_version": runtime_meta["model_version"],
            "standards_version": runtime_meta["standards_version"],
            "treatment_knowledge_version": runtime_meta["treatment_knowledge_version"],
            "utilization_knowledge_version": runtime_meta["utilization_knowledge_version"],
            "retriever_logic_version": runtime_meta["retriever_logic_version"],
            "shap_config_version": runtime_meta["shap_config_version"],
            "schema_version": runtime_meta["schema_version"],
            "prompt_version": runtime_meta["prompt_version"],
            "gemini_model": persistent_envelope["model_configured"],
            "recommendation_json": json.dumps(persistent_envelope, default=str),
        }

        tx_res = atomic_verify_and_upsert_recommendation_cache(
            sample_id=int(sample_id),
            expected_db_snapshot=expected_db_snapshot,
            snapshot_extractor_fn=extract_sample_db_snapshot,
            cache_record=cache_record,
            _before_lock_hook=_before_lock_hook,
        )
        if not tx_res.get("committed"):
            return {
                "sample_id": int(sample_id),
                "status": "stale_input",
                "cache_hit": False,
                "generated_at": None,
                "message": (
                    "Sample measurements or prediction changed while AI recommendation was being "
                    "generated. Result rolled back without caching; submit a new explicit request."
                ),
                "recommendation": None,
            }

        generated_at_iso = _format_datetime_iso(tx_res.get("generated_at"))

        return {
            "sample_id": int(sample_id),
            "status": "generated",
            "cache_hit": False,
            "generated_at": generated_at_iso,
            "recommendation": sanitize_recommendation_for_stakeholder(
                persistent_envelope, sample=raw_sample, intended_use=cleaned_use
            ),
        }
