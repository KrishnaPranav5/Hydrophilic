"""
Stage 4 deterministic knowledge retrieval and validation module.

Loads and validates verified local JSON knowledge bases (treatment methods,
safe preparation protocols, and non-potable utilization applications) and
retrieves only relevant context for Stage 5 Gemini integration without any
LLM calls, vector databases, or database mutations.
"""

import hashlib
import json
import math
import threading
from pathlib import Path

from backend.database import RuntimeResourceMismatchError
from ml.diagnosis_engine import (
    STANDARDS_PATH,
    load_standards_config,
    load_standards_with_fingerprint,
)

BASE_DIR = Path(__file__).resolve().parent.parent
TREATMENT_KNOWLEDGE_PATH = (
    BASE_DIR / "data" / "knowledge_base" / "water_treatment_knowledge.json"
)
UTILIZATION_KNOWLEDGE_PATH = (
    BASE_DIR / "data" / "knowledge_base" / "water_utilization_knowledge.json"
)
RETRIEVER_LOGIC_VERSION = "2026-12-stage4-retriever-v1.2"

ALLOWED_REFERENCE_VERIFICATION_STATUSES = frozenset({
    "fully_inspected_primary_text",
    "metadata_and_summary_verified",
    "chapter_index_verified",
    "portal_index_verified",
    "citation_verified_full_text_paywalled",
    "secondary_engineering_summary",
})

EXPECTED_16_PARAMETERS = (
    "pH",
    "Iron",
    "Nitrate",
    "Chloride",
    "Lead",
    "Zinc",
    "Color",
    "Turbidity",
    "Fluoride",
    "Copper",
    "Odor",
    "Sulfate",
    "Conductivity",
    "Chlorine",
    "Manganese",
    "Total Dissolved Solids",
)

EXCLUDED_UNVERIFIED_PARAMETERS = frozenset({"Color", "Odor", "Chlorine"})
SOURCE_FEATURE_NAMES = frozenset({"Source_Ground", "Source_Lake"})

_REQUIRED_TREATMENT_METHOD_FIELDS = (
    "method_id",
    "method_name",
    "parameter_name",
    "db_column",
    "applicable_unit",
    "unit_verification_status",
    "applicable_conditions",
    "purpose",
    "required_pretreatment",
    "process_steps",
    "treatment_limitations",
    "post_treatment_verification",
    "operational_and_safety_considerations",
    "reference_ids",
)

_REQUIRED_PREPARATION_FIELDS = (
    "protocol_id",
    "protocol_name",
    "applicable_conditions",
    "purpose",
    "process_steps",
    "limitations",
    "verification_requirements",
    "reference_ids",
)

_REQUIRED_UTILIZATION_FIELDS = (
    "application_id",
    "application_name",
    "description",
    "applicable_standards_or_requirements",
    "relevant_measured_parameters",
    "required_additional_measurements",
    "preventing_or_restricting_conditions",
    "required_pretreatment",
    "environmental_and_human_exposure_considerations",
    "verification_requirements_before_use",
    "reference_ids",
)

_REQUIRED_REFERENCE_FIELDS = (
    "reference_id",
    "title",
    "organization",
    "edition_or_year",
    "section_or_chapter",
    "applicable_context",
    "verification_status",
)

_KB_LOCK = threading.Lock()
_CACHED_KB_BUNDLE = None


class KnowledgeBaseValidationError(ValueError):
    """Raised when a knowledge base JSON file is missing, malformed, or inconsistent."""


def _load_json_with_fingerprint(file_path, label):
    """Read raw file bytes once, compute SHA-256 hex digest, and parse strict JSON."""
    path_obj = Path(file_path).resolve()
    if not path_obj.is_file():
        raise KnowledgeBaseValidationError(
            f"Missing {label} file at {path_obj}"
        )
    try:
        raw_bytes = path_obj.read_bytes()
        sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
        data = json.loads(raw_bytes.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise KnowledgeBaseValidationError(
            f"Malformed JSON in {label} ({path_obj}): {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise KnowledgeBaseValidationError(
            f"Top-level JSON structure in {label} must be an object/dict."
        )
    return data, sha256_hex, path_obj


def _load_json_file(file_path, label):
    """Read a JSON file strictly and wrap missing/malformed errors clearly."""
    data, _, _ = _load_json_with_fingerprint(file_path, label)
    return data


def _validate_references(references, label):
    """Validate reference dictionary structure, key consistency, and uniqueness."""
    if not isinstance(references, dict) or not references:
        raise KnowledgeBaseValidationError(
            f"{label} must define a non-empty 'references' dictionary."
        )
    seen_ids = set()
    for map_key, ref in references.items():
        if not isinstance(ref, dict):
            raise KnowledgeBaseValidationError(
                f"{label} reference '{map_key}' must be an object."
            )
        for field in _REQUIRED_REFERENCE_FIELDS:
            if not ref.get(field):
                raise KnowledgeBaseValidationError(
                    f"{label} reference '{map_key}' is missing required field '{field}'."
                )
        ref_id = ref["reference_id"]
        if ref_id != map_key:
            raise KnowledgeBaseValidationError(
                f"{label} reference key '{map_key}' does not match reference_id '{ref_id}'."
            )
        if ref_id in seen_ids:
            raise KnowledgeBaseValidationError(
                f"Duplicate reference_id '{ref_id}' in {label}."
            )
        ver_status = ref["verification_status"]
        if ver_status not in ALLOWED_REFERENCE_VERIFICATION_STATUSES:
            raise KnowledgeBaseValidationError(
                f"Reference '{ref_id}' has unsupported verification_status '{ver_status}'."
            )
        seen_ids.add(ref_id)
    return seen_ids


def _validate_reference_links(ref_ids, valid_ref_ids, entry_id, label):
    """Ensure every reference_id cited by an entry resolves cleanly."""
    if not isinstance(ref_ids, list) or not ref_ids:
        raise KnowledgeBaseValidationError(
            f"{label} entry '{entry_id}' must declare at least one reference_id."
        )
    for ref_id in ref_ids:
        if ref_id not in valid_ref_ids:
            raise KnowledgeBaseValidationError(
                f"{label} entry '{entry_id}' cites unknown reference_id '{ref_id}'."
            )


def _validate_step_records(records, expected_texts, owner_id, seen_step_ids, label):
    """Validate structured step identifiers, sequential ordering, mandatory flags, and text alignment."""
    if not isinstance(records, list) or len(records) != len(expected_texts):
        raise KnowledgeBaseValidationError(
            f"{label} entry '{owner_id}' step records must match exact length of step list ({len(expected_texts)})."
        )
    for idx, (rec, expected_text) in enumerate(zip(records, expected_texts), start=1):
        if not isinstance(rec, dict):
            raise KnowledgeBaseValidationError(
                f"{label} entry '{owner_id}' step record #{idx} must be a dict."
            )
        sid = rec.get("step_id")
        if not sid or not isinstance(sid, str):
            raise KnowledgeBaseValidationError(
                f"{label} entry '{owner_id}' step record #{idx} missing valid 'step_id'."
            )
        if sid in seen_step_ids:
            raise KnowledgeBaseValidationError(
                f"Duplicate step_id '{sid}' in {label}."
            )
        if rec.get("order") != idx:
            raise KnowledgeBaseValidationError(
                f"{label} step '{sid}' order {rec.get('order')!r} != expected {idx}."
            )
        if not isinstance(rec.get("mandatory"), bool):
            raise KnowledgeBaseValidationError(
                f"{label} step '{sid}' missing boolean 'mandatory' flag."
            )
        if rec.get("text") != expected_text:
            raise KnowledgeBaseValidationError(
                f"{label} step '{sid}' text diverges from canonical list entry."
            )
        concise_text = rec.get("concise_text")
        if concise_text is not None and (
            not isinstance(concise_text, str) or not concise_text.strip()
        ):
            raise KnowledgeBaseValidationError(
                f"{label} step '{sid}' concise_text must be a non-empty string when provided."
            )
        seen_step_ids.add(sid)


def validate_treatment_knowledge(treatment_kb, standards_config=None):
    """Validate schema, unit alignment, unique IDs, and reference links."""
    required_top = (
        "knowledge_base_version",
        "standards_dependency_version",
        "references",
        "parameters",
        "safe_water_preparation_protocols",
    )
    for key in required_top:
        if key not in treatment_kb or not treatment_kb[key]:
            raise KnowledgeBaseValidationError(
                f"Treatment knowledge base missing required top-level key '{key}'."
            )

    if standards_config is not None:
        expected_ver = standards_config.get("standards_version")
        dep_ver = treatment_kb.get("standards_dependency_version")
        if expected_ver != dep_ver:
            raise KnowledgeBaseValidationError(
                f"Treatment KB standards_dependency_version ({dep_ver!r}) does not match "
                f"water_quality_standards.json ({expected_ver!r})."
            )

    valid_ref_ids = _validate_references(treatment_kb["references"], "Treatment KB")

    params = treatment_kb["parameters"]
    if not isinstance(params, dict):
        raise KnowledgeBaseValidationError("Treatment KB 'parameters' must be a dict.")

    missing_params = [p for p in EXPECTED_16_PARAMETERS if p not in params]
    if missing_params:
        raise KnowledgeBaseValidationError(
            f"Treatment KB is missing parameters: {missing_params}"
        )

    unit_assumptions = (
        standards_config.get("unit_assumptions", {}) if standards_config else {}
    )
    seen_method_ids = set()
    seen_step_ids = set()

    for param_key, p_block in params.items():
        if not isinstance(p_block, dict):
            raise KnowledgeBaseValidationError(
                f"Treatment KB parameter '{param_key}' block must be a dict."
            )
        for req in ("parameter_name", "db_column", "unit_verification_status", "methods"):
            if req not in p_block or p_block[req] in (None, ""):
                raise KnowledgeBaseValidationError(
                    f"Treatment KB parameter '{param_key}' missing '{req}'."
                )
        if p_block["parameter_name"] != param_key:
            raise KnowledgeBaseValidationError(
                f"Treatment KB key '{param_key}' mismatches parameter_name '{p_block['parameter_name']}'."
            )

        if param_key in unit_assumptions:
            std_u = unit_assumptions[param_key]
            if p_block["db_column"] != std_u["db_column"]:
                raise KnowledgeBaseValidationError(
                    f"DB column mismatch for '{param_key}' vs standards JSON."
                )
            if p_block["unit_verification_status"] != std_u["unit_status"]:
                raise KnowledgeBaseValidationError(
                    f"Unit verification status mismatch for '{param_key}' vs standards JSON."
                )

        methods = p_block["methods"]
        if not isinstance(methods, list) or not methods:
            raise KnowledgeBaseValidationError(
                f"Treatment KB parameter '{param_key}' must have at least one method."
            )

        for method in methods:
            if not isinstance(method, dict):
                raise KnowledgeBaseValidationError(
                    f"Treatment method under '{param_key}' must be a dict."
                )
            for field in _REQUIRED_TREATMENT_METHOD_FIELDS:
                if field not in method:
                    raise KnowledgeBaseValidationError(
                        f"Treatment method under '{param_key}' missing field '{field}'."
                    )
                val = method[field]
                if field not in ("applicable_unit", "required_pretreatment") and not val:
                    raise KnowledgeBaseValidationError(
                        f"Treatment method '{method.get('method_id')}' has empty field '{field}'."
                    )
            method_id = method["method_id"]
            if method_id in seen_method_ids:
                raise KnowledgeBaseValidationError(
                    f"Duplicate treatment method_id '{method_id}'."
                )
            seen_method_ids.add(method_id)
            if method["parameter_name"] != param_key:
                raise KnowledgeBaseValidationError(
                    f"Method '{method_id}' parameter_name mismatches '{param_key}'."
                )
            _validate_reference_links(
                method["reference_ids"], valid_ref_ids, method_id, "Treatment KB"
            )
            _validate_step_records(
                method.get("process_step_records"),
                method["process_steps"],
                method_id,
                seen_step_ids,
                "Treatment KB",
            )

    seen_protocol_ids = set()
    for proto in treatment_kb["safe_water_preparation_protocols"]:
        if not isinstance(proto, dict):
            raise KnowledgeBaseValidationError(
                "Safe water preparation protocol entry must be a dict."
            )
        for field in _REQUIRED_PREPARATION_FIELDS:
            if not proto.get(field):
                raise KnowledgeBaseValidationError(
                    f"Safe preparation protocol '{proto.get('protocol_id')}' missing '{field}'."
                )
        proto_id = proto["protocol_id"]
        if proto_id in seen_protocol_ids:
            raise KnowledgeBaseValidationError(
                f"Duplicate preparation protocol_id '{proto_id}'."
            )
        seen_protocol_ids.add(proto_id)
        _validate_reference_links(
            proto["reference_ids"], valid_ref_ids, proto_id, "Treatment KB"
        )
        _validate_step_records(
            proto.get("process_step_records"),
            proto["process_steps"],
            proto_id,
            seen_step_ids,
            "Treatment KB",
        )

    return treatment_kb


def validate_utilization_knowledge(utilization_kb, standards_config=None):
    """Validate utilization JSON schema, unique application IDs, and reference links."""
    required_top = (
        "knowledge_base_version",
        "standards_dependency_version",
        "references",
        "applications",
    )
    for key in required_top:
        if key not in utilization_kb or not utilization_kb[key]:
            raise KnowledgeBaseValidationError(
                f"Utilization knowledge base missing required top-level key '{key}'."
            )

    if standards_config is not None:
        expected_ver = standards_config.get("standards_version")
        dep_ver = utilization_kb.get("standards_dependency_version")
        if expected_ver != dep_ver:
            raise KnowledgeBaseValidationError(
                f"Utilization KB standards_dependency_version ({dep_ver!r}) does not match "
                f"water_quality_standards.json ({expected_ver!r})."
            )

    valid_ref_ids = _validate_references(
        utilization_kb["references"], "Utilization KB"
    )

    apps = utilization_kb["applications"]
    if not isinstance(apps, list) or not apps:
        raise KnowledgeBaseValidationError(
            "Utilization KB 'applications' must be a non-empty list."
        )

    seen_app_ids = set()
    seen_util_step_ids = set()
    for app in apps:
        if not isinstance(app, dict):
            raise KnowledgeBaseValidationError("Utilization application entry must be a dict.")
        for field in _REQUIRED_UTILIZATION_FIELDS:
            if not app.get(field):
                raise KnowledgeBaseValidationError(
                    f"Utilization entry '{app.get('application_id')}' missing '{field}'."
                )
        app_id = app["application_id"]
        if app_id in seen_app_ids:
            raise KnowledgeBaseValidationError(
                f"Duplicate utilization application_id '{app_id}'."
            )
        seen_app_ids.add(app_id)
        _validate_reference_links(
            app["reference_ids"], valid_ref_ids, app_id, "Utilization KB"
        )
        _validate_step_records(
            app.get("pretreatment_step_records"),
            app["required_pretreatment"],
            app_id,
            seen_util_step_ids,
            "Utilization KB",
        )

    return utilization_kb


def load_treatment_knowledge(path=TREATMENT_KNOWLEDGE_PATH, standards_config=None):
    """Load and validate water treatment knowledge JSON."""
    data = _load_json_file(path, "Treatment KB")
    return validate_treatment_knowledge(data, standards_config=standards_config)


def load_utilization_knowledge(path=UTILIZATION_KNOWLEDGE_PATH, standards_config=None):
    """Load and validate water utilization knowledge JSON."""
    data = _load_json_file(path, "Utilization KB")
    return validate_utilization_knowledge(data, standards_config=standards_config)


def verify_kb_bundle_consistency(kb_bundle=None):
    """
    Fail closed if any loaded knowledge-base JSON file on disk changed after loading.

    Raises RuntimeResourceMismatchError if standards, treatment, or utilization files diverge.
    """
    bundle = kb_bundle if kb_bundle is not None else _CACHED_KB_BUNDLE
    if bundle is None:
        return None
    fps = bundle.get("fingerprints") or {}
    checks = (
        ("standards", fps.get("standards_path"), fps.get("standards_sha256")),
        ("treatment", fps.get("treatment_path"), fps.get("treatment_sha256")),
        ("utilization", fps.get("utilization_path"), fps.get("utilization_sha256")),
    )
    for label, path_str, expected_sha in checks:
        if not path_str or not expected_sha:
            raise RuntimeResourceMismatchError(
                f"Cached {label} KB lacks path/fingerprint metadata; restart required."
            )
        p = Path(path_str)
        if not p.is_file():
            raise RuntimeResourceMismatchError(
                f"Loaded {label} KB file is missing on disk ({p}); restart required."
            )
        disk_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if disk_sha != expected_sha:
            raise RuntimeResourceMismatchError(
                f"Loaded {label} KB SHA-256 ({expected_sha[:12]}...) no longer matches "
                f"file on disk ({disk_sha[:12]}...); application restart is required."
            )
    return fps


def get_cached_knowledge_base(
    treatment_path=TREATMENT_KNOWLEDGE_PATH,
    utilization_path=UTILIZATION_KNOWLEDGE_PATH,
    standards_path=STANDARDS_PATH,
    verify_consistency=True,
):
    """Load, validate, fingerprint, and cache all knowledge bases safely for request reuse."""
    global _CACHED_KB_BUNDLE
    req_std = str(Path(standards_path).resolve())
    req_trt = str(Path(treatment_path).resolve())
    req_util = str(Path(utilization_path).resolve())

    with _KB_LOCK:
        if _CACHED_KB_BUNDLE is not None:
            fps = _CACHED_KB_BUNDLE.get("fingerprints") or {}
            if (
                fps.get("standards_path") == req_std
                and fps.get("treatment_path") == req_trt
                and fps.get("utilization_path") == req_util
            ):
                if verify_consistency:
                    verify_kb_bundle_consistency(_CACHED_KB_BUNDLE)
                return _CACHED_KB_BUNDLE
            # Custom non-default path load requested without resetting global default
            standards_cfg, std_sha, std_path = load_standards_with_fingerprint(standards_path)
            trt_raw, trt_sha, trt_path = _load_json_with_fingerprint(treatment_path, "Treatment KB")
            util_raw, util_sha, util_path = _load_json_with_fingerprint(utilization_path, "Utilization KB")
            return {
                "standards": standards_cfg,
                "treatment": validate_treatment_knowledge(trt_raw, standards_config=standards_cfg),
                "utilization": validate_utilization_knowledge(util_raw, standards_config=standards_cfg),
                "fingerprints": {
                    "standards_sha256": std_sha,
                    "treatment_sha256": trt_sha,
                    "utilization_sha256": util_sha,
                    "standards_path": str(std_path),
                    "treatment_path": str(trt_path),
                    "utilization_path": str(util_path),
                },
            }

        standards_cfg, std_sha, std_path = load_standards_with_fingerprint(standards_path)
        trt_raw, trt_sha, trt_path = _load_json_with_fingerprint(treatment_path, "Treatment KB")
        util_raw, util_sha, util_path = _load_json_with_fingerprint(utilization_path, "Utilization KB")
        treatment_kb = validate_treatment_knowledge(trt_raw, standards_config=standards_cfg)
        utilization_kb = validate_utilization_knowledge(util_raw, standards_config=standards_cfg)
        _CACHED_KB_BUNDLE = {
            "standards": standards_cfg,
            "treatment": treatment_kb,
            "utilization": utilization_kb,
            "fingerprints": {
                "standards_sha256": std_sha,
                "treatment_sha256": trt_sha,
                "utilization_sha256": util_sha,
                "standards_path": str(std_path),
                "treatment_path": str(trt_path),
                "utilization_path": str(util_path),
            },
        }
        return _CACHED_KB_BUNDLE


def reset_cached_knowledge_base():
    """Clear cached knowledge base bundle (for deterministic unit testing)."""
    global _CACHED_KB_BUNDLE
    with _KB_LOCK:
        _CACHED_KB_BUNDLE = None


def _finite_float(value):
    """Parse finite numeric sample value or return None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _extract_violated_parameters(diagnosis_result):
    """Collect compliance-violated potable parameters, skipping conditional operational guidance."""
    by_param = {}
    for finding in (
        diagnosis_result.get("bis_drinking_findings", [])
        + diagnosis_result.get("who_drinking_findings", [])
    ):
        if (
            finding.get("is_compliance_violation") is False
            or finding.get("finding_type") == "conditional_operational_guidance"
            or finding.get("status") == "outside_who_operational_range"
            or finding.get("severity") == "operational_advisory"
        ):
            continue
        param = finding["parameter"]
        entry = by_param.setdefault(
            param,
            {
                "parameter": param,
                "unit": finding.get("unit"),
                "unit_status": finding.get("unit_status"),
                "recorded_value": finding.get("recorded_value"),
                "highest_severity": finding.get("severity"),
                "statuses": [],
                "standards": [],
            },
        )
        if finding.get("status") not in entry["statuses"]:
            entry["statuses"].append(finding.get("status"))
        if finding.get("standard") not in entry["standards"]:
            entry["standards"].append(finding.get("standard"))
        if finding.get("severity") in ("verified_serious", "potential_serious"):
            entry["highest_severity"] = finding["severity"]
    return by_param


def _build_treatment_entry(method, param_trigger_info, source_type):
    """Format one verified treatment method with provisional & source context."""
    unit_status = method["unit_verification_status"]
    return {
        "method_id": method["method_id"],
        "method_name": method["method_name"],
        "parameter_name": method["parameter_name"],
        "db_column": method["db_column"],
        "applicable_unit": method["applicable_unit"],
        "unit_verification_status": unit_status,
        "provisional_assessment": unit_status == "assumed",
        "trigger_reason": {
            "recorded_value": param_trigger_info["recorded_value"],
            "standards": param_trigger_info["standards"],
            "statuses": param_trigger_info["statuses"],
            "highest_severity": param_trigger_info["highest_severity"],
        },
        "source_applicability": {
            "sample_source": source_type,
            "supported_sources": method["applicable_conditions"].get("source_types", []),
            "source_notes": method["applicable_conditions"].get("source_notes"),
        },
        "purpose": method["purpose"],
        "required_pretreatment": list(method["required_pretreatment"]),
        "process_steps": list(method["process_steps"]),
        "process_step_records": [dict(s) for s in method["process_step_records"]],
        "treatment_limitations": list(method["treatment_limitations"]),
        "post_treatment_verification": list(method["post_treatment_verification"]),
        "operational_and_safety_considerations": list(
            method["operational_and_safety_considerations"]
        ),
        "reference_ids": list(method["reference_ids"]),
    }


def _select_treatment_methods_for_violations(
    violated_by_param, treatment_kb, source_type
):
    """Select verified treatment entries ONLY for assessed BIS/WHO violations."""
    retrieved = []
    excluded_advisory_notes = []
    params_cfg = treatment_kb["parameters"]

    for param_name, trigger_info in violated_by_param.items():
        if param_name in EXCLUDED_UNVERIFIED_PARAMETERS:
            excluded_advisory_notes.append(
                f"{param_name} is excluded from auto-triggered treatment under unverified unit policy."
            )
            continue
        p_block = params_cfg.get(param_name)
        if not p_block:
            continue
        for method in p_block["methods"]:
            supported_sources = method["applicable_conditions"].get(
                "source_types", ["Ground", "Lake"]
            )
            if source_type and source_type not in supported_sources:
                continue
            retrieved.append(_build_treatment_entry(method, trigger_info, source_type))

    return retrieved, excluded_advisory_notes


def _evaluate_utilization_application(app, sample, diagnosis_result, treatment_kb):
    """Evaluate one non-potable utilization application cleanly and deterministically."""
    app_id = app["application_id"]
    non_potable = diagnosis_result.get("non_potable_assessments", {})
    class_e = non_potable.get("irrigation_cooling", {})
    construction = non_potable.get("construction", {})

    ph = _finite_float(sample.get("pH"))
    ec = _finite_float(sample.get("Conductivity"))
    tds = _finite_float(sample.get("Total_Dissolved_Solids"))
    chloride = _finite_float(sample.get("Chloride"))
    sulfate = _finite_float(sample.get("Sulfate"))
    iron = _finite_float(sample.get("Iron"))
    manganese = _finite_float(sample.get("Manganese"))
    turbidity = _finite_float(sample.get("Turbidity"))
    fluoride = _finite_float(sample.get("Fluoride"))
    lead = _finite_float(sample.get("Lead"))

    status = "candidate_pending_lab_verification"
    restrictions = []
    incompatibility_reasons = []
    required_pretreatment = list(app["required_pretreatment"])
    pretreatment_targets = set()

    if app_id == "UTIL-IND-COOL-01":
        if (ec is not None and ec > 4500.0) or (chloride is not None and chloride > 1000.0):
            status = "excluded_incompatible"
            incompatibility_reasons.append(
                "Extreme conductivity/chloride makes direct cooling make-up impractical without desalination."
            )
        else:
            if not class_e.get("within_assessed_limits", True):
                for v in class_e.get("violations", []):
                    restrictions.append(
                        f"CPCB Class E baseline exceedance: {v['parameter']}={v['recorded_value']} "
                        f"({v['direction']} {v['limit']})."
                    )
                    if v["parameter"] == "pH":
                        pretreatment_targets.add("pH")
                    elif v["parameter"] in ("Conductivity", "Total Dissolved Solids", "Chloride", "Sulfate"):
                        pretreatment_targets.add(v["parameter"])
            if iron is not None and iron > 0.3:
                restrictions.append(
                    f"Iron={iron} mg/L (assumed) risks heat-exchanger/cooling-fill bio-mineral fouling."
                )
                pretreatment_targets.add("Iron")
            if manganese is not None and manganese > 0.3:
                restrictions.append(
                    f"Manganese={manganese} mg/L (assumed) risks scale deposits."
                )
                pretreatment_targets.add("Manganese")
            if turbidity is not None and turbidity > 5.0:
                restrictions.append(
                    f"Turbidity={turbidity} NTU (assumed) risks fouling cooling tower nozzles/fill."
                )
                pretreatment_targets.add("Turbidity")
            if restrictions:
                status = "restricted_requires_pretreatment_and_verification"
            restrictions.append(
                "CPCB Class E pH/EC compliance alone does not certify cooling-tower suitability without hardness, alkalinity, silica, NH3-N, and Legionella control checks."
            )

    elif app_id == "UTIL-IND-PROC-01":
        severe_acidic_toxic = (ph is not None and ph < 5.0) and (
            (fluoride is not None and fluoride > 3.0)
            or (lead is not None and lead > 0.01)
            or (iron is not None and iron > 0.3)
        )
        if severe_acidic_toxic or (lead is not None and lead > 0.01):
            status = "excluded_incompatible"
            incompatibility_reasons.append(
                "Direct industrial process/boiler use is incompatible due to strongly acidic corrosive matrix and/or toxic metal/fluoride levels without dedicated full-stream industrial treatment plant design."
            )
        else:
            if ph is not None and (ph < 6.0 or ph > 8.5):
                restrictions.append(f"pH={ph} outside 6.0-8.5 process baseline.")
                pretreatment_targets.add("pH")
            if tds is not None and tds > 500.0:
                restrictions.append(
                    f"TDS={tds} mg/L (assumed) requires softening/demineralization/RO for boilers or sensitive processes."
                )
                pretreatment_targets.add("Total Dissolved Solids")
            if iron is not None and iron > 0.3:
                restrictions.append(f"Iron={iron} mg/L (assumed) stains products and fouls boilers.")
                pretreatment_targets.add("Iron")
            if restrictions:
                status = "restricted_requires_pretreatment_and_verification"
            restrictions.append(
                "Industrial processing differs from cooling water and requires sector-specific OEM/ASME/ASTM verification."
            )

    elif app_id == "UTIL-CONSTR-01":
        if (chloride is not None and chloride > 2000.0) or (sulfate is not None and sulfate > 400.0):
            status = "excluded_incompatible"
            incompatibility_reasons.append(
                "Exceeds IS 456:2000 Clause 5.4 PCC chloride (> 2000 mg/L) or sulfate (> 400 mg/L) cap without desalination."
            )
        else:
            for v in construction.get("violations", []):
                if v["rule"] == "pH":
                    restrictions.append(
                        f"IS 456:2000 requires pH >= 6.0 (recorded pH={v['recorded_value']}); unusable unneutralized."
                    )
                    pretreatment_targets.add("pH")
                elif v["rule"] == "Chloride_RCC":
                    restrictions.append(
                        f"Chloride={v['recorded_value']} mg/L (assumed) exceeds RCC limit (500 mg/L); ineligible for reinforced steel concrete (PCC candidate only if IS 3025 solids pass)."
                    )
            if restrictions:
                status = "restricted_requires_pretreatment_and_verification"
            restrictions.append(
                "TDS is NOT equivalent to IS 3025 Total Inorganic Solids (<= 3000 mg/L); gravimetric solids and cube strength verification remain mandatory."
            )

    elif app_id == "UTIL-AGRI-IRR-01":
        toxic_acid_combo = (ph is not None and ph < 5.5) and (
            (fluoride is not None and fluoride > 2.0) or (lead is not None and lead > 0.01)
        )
        if (
            toxic_acid_combo
            or (lead is not None and lead > 0.01)
            or (ec is not None and ec > 3000.0)
        ):
            status = "excluded_incompatible"
            incompatibility_reasons.append(
                "Excluded for agricultural irrigation due to acidic mobility with toxic Fluoride/Lead hazard and/or extreme salinity (> 3000 uS/cm)."
            )
        else:
            if not class_e.get("within_assessed_limits", True):
                for v in class_e.get("violations", []):
                    restrictions.append(
                        f"CPCB Class E irrigation violation: {v['parameter']}={v['recorded_value']} ({v['direction']} {v['limit']})."
                    )
                    pretreatment_targets.add(v["parameter"])
            if fluoride is not None and fluoride > 1.5:
                restrictions.append(
                    f"Elevated Fluoride={fluoride} mg/L (assumed) requires agronomy review for crop uptake and groundwater leaching."
                )
            if restrictions:
                status = "restricted_requires_pretreatment_and_verification"
            restrictions.append(
                "CPCB Class E pH/EC compliance alone cannot confirm agricultural suitability without SAR, Boron, RSC, soil texture, crop tolerance, and pathogen verification."
            )

    elif app_id == "UTIL-TOIL-FLUSH-01":
        if (chloride is not None and chloride > 1000.0) or (tds is not None and tds > 2100.0):
            status = "excluded_incompatible"
            incompatibility_reasons.append(
                "Severe chloride/TDS would rapidly corrode dual-plumbing flush hardware without desalination."
            )
        else:
            if ph is not None and (ph < 6.5 or ph > 8.5):
                restrictions.append(
                    f"pH={ph} outside dual-plumbing target (6.5-8.5); requires controlled neutralization prior to flushing distribution."
                )
                pretreatment_targets.add("pH")
            if iron is not None and iron > 0.3:
                restrictions.append(
                    f"Iron={iron} mg/L (assumed) will cause rust staining and biofilm fouling unless removed beforehand."
                )
                pretreatment_targets.add("Iron")
            if manganese is not None and manganese > 0.1:
                restrictions.append(
                    f"Manganese={manganese} mg/L (assumed) risks fixture staining unless removed."
                )
                pretreatment_targets.add("Manganese")
            if turbidity is not None and turbidity > 5.0:
                restrictions.append(
                    f"Turbidity={turbidity} NTU (assumed) exceeds CPHEEO <= 5 NTU flushing target."
                )
                pretreatment_targets.add("Turbidity")
            if restrictions:
                status = "restricted_requires_pretreatment_and_verification"

    elif app_id == "UTIL-DUST-SUPP-01":
        if (lead is not None and lead > 0.01) or (
            (ph is not None and ph < 5.5) and (fluoride is not None and fluoride > 1.5)
        ):
            status = "excluded_incompatible"
            incompatibility_reasons.append(
                "Excluded for open municipal dust suppression because strongly acidic spray combined with elevated Fluoride (> 1.5 mg/L) or Lead (> 0.01 mg/L) creates public aerosol/runoff exposure hazards."
            )
        else:
            if ph is not None and (ph < 6.5 or ph > 8.5):
                restrictions.append(
                    f"pH={ph} requires buffering into 6.5-8.5 before tanker spraying."
                )
                pretreatment_targets.add("pH")
            if turbidity is not None and turbidity > 5.0:
                restrictions.append(
                    f"Turbidity={turbidity} NTU (assumed) may require settling/straining to prevent spray-nozzle clogging."
                )
                pretreatment_targets.add("Turbidity")
            if restrictions:
                status = "restricted_requires_pretreatment_and_verification"

    pretreatment_method_ids = []
    for p_name in sorted(pretreatment_targets):
        p_entry = treatment_kb["parameters"].get(p_name)
        if p_entry and p_entry["methods"]:
            pretreatment_method_ids.append(p_entry["methods"][0]["method_id"])

    return {
        "application_id": app_id,
        "application_name": app["application_name"],
        "suitability_status": status,
        "description": app["description"],
        "applicable_standards_or_requirements": list(
            app["applicable_standards_or_requirements"]
        ),
        "relevant_measured_parameters": list(app["relevant_measured_parameters"]),
        "restrictions": restrictions,
        "incompatibility_reasons": incompatibility_reasons,
        "required_pretreatment": required_pretreatment,
        "pretreatment_step_records": [dict(s) for s in app["pretreatment_step_records"]],
        "recommended_pretreatment_method_ids": pretreatment_method_ids,
        "required_additional_measurements": list(app["required_additional_measurements"]),
        "environmental_and_human_exposure_considerations": list(
            app["environmental_and_human_exposure_considerations"]
        ),
        "verification_requirements_before_use": list(
            app["verification_requirements_before_use"]
        ),
        "reference_ids": list(app["reference_ids"]),
    }


def _select_safe_preparation_protocols(diagnosis_result, treatment_kb, source_type):
    """Select verified final drinking preparation and verification protocols."""
    protocols = {
        p["protocol_id"]: p for p in treatment_kb["safe_water_preparation_protocols"]
    }
    selected_ids = ["PREP-SAFE-BASE-01"]

    turbidity_findings = [
        f for f in diagnosis_result.get("bis_drinking_findings", [])
        if f["parameter"] == "Turbidity"
    ]
    if source_type == "Lake" or turbidity_findings:
        selected_ids.append("PREP-SAFE-FILT-01")

    selected_ids.append("PREP-SAFE-DISINF-01")

    non_serious_remaining = [
        f
        for f in diagnosis_result.get("bis_drinking_findings", [])
        if f.get("severity") not in ("verified_serious", "potential_serious")
    ]
    if non_serious_remaining:
        selected_ids.append("PREP-SAFE-REM-01")

    selected_ids.extend(["PREP-SAFE-MICRO-01", "PREP-SAFE-STOR-01"])

    return [
        {
            "protocol_id": protocols[pid]["protocol_id"],
            "protocol_name": protocols[pid]["protocol_name"],
            "applicable_conditions": protocols[pid]["applicable_conditions"],
            "purpose": protocols[pid]["purpose"],
            "process_steps": list(protocols[pid]["process_steps"]),
            "process_step_records": [
                dict(s) for s in protocols[pid]["process_step_records"]
            ],
            "limitations": list(protocols[pid]["limitations"]),
            "verification_requirements": list(
                protocols[pid]["verification_requirements"]
            ),
            "reference_ids": list(protocols[pid]["reference_ids"]),
        }
        for pid in selected_ids
        if pid in protocols
    ]


def _analyze_shap_guardrails(shap_explanation, violated_by_param):
    """Treat SHAP strictly as explanation context and detect SHAP-vs-standards conflicts."""
    if not shap_explanation:
        return {
            "shap_available": False,
            "guardrail_rules": [
                "Standards diagnosis solely determines treatment or restriction triggers.",
                "Source_Ground and Source_Lake are excluded from treatment targeting.",
            ],
            "top_towards_unsafe": [],
            "top_against_unsafe": [],
            "conflicts_detected": [],
        }

    contrib_map = {
        c["feature"]: c for c in shap_explanation.get("feature_contributions", [])
    }
    conflicts = []

    for param_name, v_info in violated_by_param.items():
        c = contrib_map.get(param_name)
        if c and c.get("shap_value", 0.0) < 0:
            conflicts.append({
                "conflict_type": "standards_violation_retained_despite_negative_shap",
                "parameter": param_name,
                "shap_value": c["shap_value"],
                "shap_direction": c["direction"],
                "standards_statuses": v_info["statuses"],
                "highest_severity": v_info["highest_severity"],
                "resolution": (
                    f"Regulatory/corrective priority for {param_name} is RETAINED from standards diagnosis "
                    f"even though SHAP is negative ({c['shap_value']:+.6f})."
                ),
            })

    for c in shap_explanation.get("ranked_feature_contributions", []):
        if c.get("shap_value", 0.0) <= 0:
            continue
        feat = c["feature"]
        if feat in SOURCE_FEATURE_NAMES:
            conflicts.append({
                "conflict_type": "source_feature_ignored_for_treatment",
                "parameter": feat,
                "shap_value": c["shap_value"],
                "resolution": f"{feat} is an ML source indicator and never triggers chemical treatment.",
            })
        elif feat in EXCLUDED_UNVERIFIED_PARAMETERS:
            conflicts.append({
                "conflict_type": "excluded_unverified_parameter_in_shap",
                "parameter": feat,
                "shap_value": c["shap_value"],
                "resolution": (
                    f"{feat} contributed positively in SHAP ({c['shap_value']:+.6f}) but remains excluded "
                    "from automated regulatory compliance and treatment triggers due to unverified units."
                ),
            })
        elif feat not in violated_by_param:
            conflicts.append({
                "conflict_type": "no_treatment_triggered_by_positive_shap_alone",
                "parameter": feat,
                "shap_value": c["shap_value"],
                "resolution": (
                    f"{feat} has a positive SHAP shift ({c['shap_value']:+.6f}) without violating BIS/WHO limits; "
                    "not recommended for corrective treatment by SHAP alone."
                ),
            })

    return {
        "shap_available": True,
        "explained_class": shap_explanation.get("explained_class_label", "Unsafe"),
        "explanation_output_space": shap_explanation.get("explanation_output_space"),
        "top_towards_unsafe": list(
            shap_explanation.get("top_contributors_towards_unsafe", [])
        ),
        "top_against_unsafe": list(
            shap_explanation.get("top_contributors_against_unsafe", [])
        ),
        "conflicts_detected": conflicts,
        "guardrail_rules": [
            "SHAP contributions serve only as internal ML decision context and never override BIS/WHO standards.",
            "A negative SHAP value never cancels a verified or potential standards violation.",
            "A positive SHAP value never triggers treatment without an assessed regulatory/operational requirement.",
            "Source_Ground and Source_Lake are never treated as chemical contaminants.",
        ],
    }


def _collect_cited_references(
    treatment_entries,
    utilization_entries,
    preparation_entries,
    treatment_kb,
    utilization_kb,
):
    """Deduplicate all cited references and summarize verification tiers honestly."""
    combined_pool = {}
    combined_pool.update(treatment_kb.get("references", {}))
    combined_pool.update(utilization_kb.get("references", {}))

    cited_ids = []
    seen = set()
    for bucket in (treatment_entries, utilization_entries, preparation_entries):
        for entry in bucket:
            entry_levels = {}
            partial = False
            for ref_id in entry.get("reference_ids", []):
                if ref_id in combined_pool:
                    v_tier = combined_pool[ref_id]["verification_status"]
                    entry_levels[ref_id] = v_tier
                    if v_tier != "fully_inspected_primary_text":
                        partial = True
                if ref_id not in seen:
                    seen.add(ref_id)
                    cited_ids.append(ref_id)
            entry["reference_verification_levels"] = entry_levels
            entry["partially_verified_references_present"] = partial

    ref_records = {
        rid: combined_pool[rid] for rid in cited_ids if rid in combined_pool
    }
    by_tier = {tier: [] for tier in sorted(ALLOWED_REFERENCE_VERIFICATION_STATUSES)}
    for rid, rec in ref_records.items():
        by_tier.setdefault(rec["verification_status"], []).append(rid)

    any_partial = any(
        rec["verification_status"] != "fully_inspected_primary_text"
        for rec in ref_records.values()
    )
    summary = {
        "total_cited_references": len(ref_records),
        "all_fully_inspected": bool(ref_records) and not any_partial,
        "any_partially_verified": any_partial,
        "ids_by_verification_tier": by_tier,
        "handling_note": (
            "Partially verified references (chapter-index, metadata/summary, portal-index, paywalled citation, or secondary engineering summary) document conceptual methodology only; site jar/lab testing and specialist engineering sign-off are required before field implementation."
            if any_partial
            else "All cited references verified at primary-text tier."
        ),
    }
    return cited_ids, ref_records, summary


def retrieve_knowledge_for_sample(
    sample,
    diagnosis_result,
    shap_explanation=None,
    *,
    intended_use=None,
    ml_category=None,
    effective_recommendation_mode=None,
    source_type=None,
    treatment_kb=None,
    utilization_kb=None,
    standards_config=None,
):
    """
    Retrieve strictly relevant treatment, utilization, and preparation knowledge.

    Operates strictly read-only and deterministically without LLM calls.
    """
    if not isinstance(sample, dict) or not isinstance(diagnosis_result, dict):
        raise TypeError("sample and diagnosis_result must both be dicts.")

    bundle = None
    if treatment_kb is None or utilization_kb is None or standards_config is None:
        bundle = get_cached_knowledge_base()
    stds = standards_config or bundle["standards"]
    trt_kb = validate_treatment_knowledge(
        treatment_kb or bundle["treatment"], standards_config=stds
    )
    util_kb = validate_utilization_knowledge(
        utilization_kb or bundle["utilization"], standards_config=stds
    )

    sample_id = sample.get("Sample_ID", diagnosis_result.get("sample_id"))
    diag_id = diagnosis_result.get("sample_id")
    if sample_id is not None and diag_id is not None and int(sample_id) != int(diag_id):
        raise ValueError(
            f"Sample_ID mismatch between sample ({sample_id}) and diagnosis ({diag_id})."
        )
    if shap_explanation is not None:
        shap_id = shap_explanation.get("sample_id")
        if sample_id is not None and shap_id is not None and int(sample_id) != int(shap_id):
            raise ValueError(
                f"Sample_ID mismatch between sample ({sample_id}) and SHAP ({shap_id})."
            )

    resolved_source = source_type or diagnosis_result.get("source") or sample.get("Source")
    resolved_intended_use = intended_use or diagnosis_result.get("intended_use", "drinking_water")
    resolved_ml_category = ml_category or diagnosis_result.get("ml_category")
    resolved_mode = (
        effective_recommendation_mode
        or diagnosis_result.get("effective_recommendation_mode")
    )

    violated_by_param = _extract_violated_parameters(diagnosis_result)
    conditional_operational_guidance = list(
        diagnosis_result.get("conditional_operational_guidance")
        or [
            f
            for f in diagnosis_result.get("who_drinking_findings", [])
            if (
                f.get("is_compliance_violation") is False
                or f.get("finding_type") == "conditional_operational_guidance"
                or f.get("status") == "outside_who_operational_range"
            )
        ]
    )
    shap_guardrails = _analyze_shap_guardrails(shap_explanation, violated_by_param)

    relevant_treatment = []
    relevant_utilization = []
    relevant_preparation = []
    application_restrictions = []
    excluded_applications = []
    advisory_notes = []

    drinking_reqs = list(
        stds.get("intended_use_profiles", {}).get("drinking_water_missing_lab_tests", [])
    )
    missing_lab_by_application = {
        "drinking_water": list(
            diagnosis_result.get("required_lab_verification", [])
            if resolved_intended_use == "drinking_water" and resolved_mode != "Alternative_Water_Utilization"
            else drinking_reqs
        )
    }
    relevant_missing_lab_reqs = []

    if resolved_mode == "Alternative_Water_Utilization":
        for app in util_kb["applications"]:
            evaluated = _evaluate_utilization_application(
                app, sample, diagnosis_result, trt_kb
            )
            relevant_utilization.append(evaluated)
            app_id = evaluated["application_id"]
            missing_lab_by_application[app_id] = list(
                evaluated["required_additional_measurements"]
            )
            if evaluated["suitability_status"] == "excluded_incompatible":
                excluded_applications.append({
                    "application_id": app_id,
                    "application_name": evaluated["application_name"],
                    "reasons": evaluated["incompatibility_reasons"],
                })
            else:
                if evaluated["restrictions"]:
                    application_restrictions.append({
                        "application_id": app_id,
                        "application_name": evaluated["application_name"],
                        "suitability_status": evaluated["suitability_status"],
                        "restrictions": evaluated["restrictions"],
                        "required_pretreatment": evaluated["required_pretreatment"],
                    })
                for req in evaluated["required_additional_measurements"]:
                    if req not in relevant_missing_lab_reqs:
                        relevant_missing_lab_reqs.append(req)

        # Include only pretreatment methods actually referenced by non-excluded applications
        needed_pretreat_ids = {
            mid
            for app_eval in relevant_utilization
            if app_eval["suitability_status"] != "excluded_incompatible"
            for mid in app_eval["recommended_pretreatment_method_ids"]
        }
        if needed_pretreat_ids:
            for p_name, p_block in trt_kb["parameters"].items():
                if p_name in EXCLUDED_UNVERIFIED_PARAMETERS:
                    continue
                for method in p_block["methods"]:
                    if method["method_id"] in needed_pretreat_ids:
                        val = _finite_float(sample.get(p_block["db_column"]))
                        trigger_info = violated_by_param.get(
                            p_name,
                            {
                                "recorded_value": val,
                                "standards": ["NON_POTABLE_PRETREATMENT"],
                                "statuses": ["pretreatment_required_for_reuse"],
                                "highest_severity": "operational_pretreatment",
                            },
                        )
                        relevant_treatment.append(
                            _build_treatment_entry(method, trigger_info, resolved_source)
                        )

    elif resolved_mode in (
        "Targeted_Corrective_Treatment",
        "Corrective_Assessment_And_Verification_Override",
    ):
        relevant_missing_lab_reqs = list(missing_lab_by_application["drinking_water"])
        relevant_treatment, advisory_notes = _select_treatment_methods_for_violations(
            violated_by_param, trt_kb, resolved_source
        )
        # Include mandatory disinfection and microbiological confirmation after corrective steps
        prep_protocols = _select_safe_preparation_protocols(
            diagnosis_result, trt_kb, resolved_source
        )
        relevant_preparation = [
            p
            for p in prep_protocols
            if p["protocol_id"] in ("PREP-SAFE-DISINF-01", "PREP-SAFE-MICRO-01", "PREP-SAFE-STOR-01")
        ]

    else:  # Final_Drinking_Preparation_And_Verification
        relevant_missing_lab_reqs = list(missing_lab_by_application["drinking_water"])
        relevant_preparation = _select_safe_preparation_protocols(
            diagnosis_result, trt_kb, resolved_source
        )

    cited_ref_ids, cited_refs, ref_ver_summary = _collect_cited_references(
        relevant_treatment,
        relevant_utilization,
        relevant_preparation,
        trt_kb,
        util_kb,
    )

    partial_treatment_support = bool(relevant_treatment) and ref_ver_summary["any_partially_verified"]

    # Assess insufficient-information and specialist requirements honestly
    if resolved_mode == "Alternative_Water_Utilization":
        supported_only = [
            u
            for u in relevant_utilization
            if u["suitability_status"] == "candidate_pending_lab_verification"
        ]
        insufficient_required = len(supported_only) == 0 or len(relevant_missing_lab_reqs) > 0
        insufficient_reason = (
            "No alternative non-potable application is immediately verified suitable without pretreatment and/or missing laboratory tests."
            if not supported_only
            else "Candidate non-potable uses require application-specific laboratory confirmation before operational commissioning."
        )
        specialist_required = len(supported_only) == 0 or partial_treatment_support
    else:
        insufficient_required = len(relevant_missing_lab_reqs) > 0
        insufficient_reason = (
            "Potable compliance cannot be certified from 16 physicochemical parameters alone; microbiological testing (Coliforms/E. coli), residual chlorine, and unmeasured toxic chemical verification are missing."
        )
        specialist_required = (
            resolved_mode == "Corrective_Assessment_And_Verification_Override"
            or bool(diagnosis_result.get("serious_violation"))
            or bool(diagnosis_result.get("potential_serious_violation"))
            or partial_treatment_support
        )

    unit_limitations = {
        "verified_units": [
            p for p, u in stds["unit_assumptions"].items() if u["unit_status"] == "verified"
        ],
        "assumed_units_provisional": [
            f"{p} ({u['unit']})"
            for p, u in stds["unit_assumptions"].items()
            if u["unit_status"] == "assumed"
        ],
        "unverified_excluded_from_triggers": [
            p
            for p, u in stds["unit_assumptions"].items()
            if u["unit_status"] == "unverified_excluded"
        ],
        "assessment_limitations": list(
            diagnosis_result.get("assessment_limitations", [])
        ),
        "advisory_notes": advisory_notes,
    }

    approved_step_lookup = {}
    for m in relevant_treatment:
        for st in m.get("process_step_records", []):
            approved_step_lookup[st["step_id"]] = {
                **st,
                "owner_id": m["method_id"],
                "owner_type": "treatment_method",
            }
    for u in relevant_utilization:
        if u["suitability_status"] != "excluded_incompatible":
            for st in u.get("pretreatment_step_records", []):
                approved_step_lookup[st["step_id"]] = {
                    **st,
                    "owner_id": u["application_id"],
                    "owner_type": "utilization_pretreatment",
                }
    for p in relevant_preparation:
        for st in p.get("process_step_records", []):
            approved_step_lookup[st["step_id"]] = {
                **st,
                "owner_id": p["protocol_id"],
                "owner_type": "preparation_protocol",
            }

    return {
        "sample_id": sample_id,
        "source": resolved_source,
        "intended_use": resolved_intended_use,
        "original_ml_category": resolved_ml_category,
        "effective_recommendation_mode": resolved_mode,
        "override_active": (
            resolved_mode == "Corrective_Assessment_And_Verification_Override"
        ),
        "compliance_flags": {
            "verified_violation": bool(diagnosis_result.get("verified_violation")),
            "serious_violation": bool(diagnosis_result.get("serious_violation")),
            "potential_violation": bool(diagnosis_result.get("potential_violation")),
            "potential_serious_violation": bool(
                diagnosis_result.get("potential_serious_violation")
            ),
        },
        "conditional_operational_guidance": conditional_operational_guidance,
        "relevant_treatment_knowledge": relevant_treatment,
        "relevant_alternative_utilization_knowledge": relevant_utilization,
        "relevant_final_preparation_knowledge": relevant_preparation,
        "approved_step_lookup": approved_step_lookup,
        "application_restrictions": application_restrictions,
        "excluded_applications": excluded_applications,
        "missing_laboratory_verification_requirements": relevant_missing_lab_reqs,
        "missing_laboratory_verification_by_application": missing_lab_by_application,
        "relevant_reference_ids": cited_ref_ids,
        "relevant_references": cited_refs,
        "reference_verification_summary": ref_ver_summary,
        "measurement_unit_limitations": unit_limitations,
        "shap_guardrail_summary": shap_guardrails,
        "knowledge_base_versions": {
            "standards_version": stds["standards_version"],
            "treatment_knowledge_version": trt_kb["knowledge_base_version"],
            "utilization_knowledge_version": util_kb["knowledge_base_version"],
            "retriever_logic_version": RETRIEVER_LOGIC_VERSION,
        },
        "insufficient_information_status": {
            "insufficient_information": insufficient_required,
            "specialist_assessment_required": specialist_required,
            "partially_verified_reference_support": partial_treatment_support,
            "missing_verification_count": len(relevant_missing_lab_reqs),
            "reason": insufficient_reason,
        },
    }
