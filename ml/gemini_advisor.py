"""
Stage 5 Google Gemini recommendation service with strong grounding and validation.

Reuses the existing Random Forest model loader/predictor, Stage 2 diagnosis engine,
Stage 3 TreeSHAP explainer, and Stage 4 JSON knowledge bases/retriever to produce
structured, deterministic-table-backed recommendations for a single water sample.
"""

import math
import os
import re
import threading
import time
from typing import Literal, Optional

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, ConfigDict, Field

from backend.database import (
    CLASS_LABELS,
    is_valid_probability,
    load_env_file,
)
from ml.diagnosis_engine import diagnose_water_sample
from ml.knowledge_retriever import (
    EXPECTED_16_PARAMETERS,
    get_cached_knowledge_base,
    retrieve_knowledge_for_sample,
)
from ml.model_loader import predict_water_quality_batch
from ml.prediction_service import (
    get_cached_model_bundle,
    verify_loaded_model_consistency,
)
from ml.shap_explainer import explain_water_sample

DEFAULT_GEMINI_MODEL = "gemini-3.6-flash"
DEFAULT_TIMEOUT_SECONDS = 60.0
MAX_TRANSIENT_ATTEMPTS = 2  # Bounded retry: max 1 retry only for transient timeout/5xx; SDK retries fixed at 1.

SCHEMA_VERSION = "2026-12-stage5-v2"
VALIDATION_VERSION = "2026-12-stage5-val-v2"
PROMPT_VERSION = "2026-12-stage5-prompt-v2"
GEMINI_GENERATION_SETTINGS = {
    "temperature": 0.1,
    "max_output_tokens": 8192,
    "thinking_level": "LOW",
    "response_mime_type": "application/json",
}

_CLIENT_LOCK = threading.Lock()
_CACHED_CLIENT = None
_CACHED_CLIENT_KEY_FINGERPRINT = None


# ---------------------------------------------------------------------------
# Category-specific Pydantic schemas for Gemini structured JSON output
# ---------------------------------------------------------------------------


class _StrictBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CriticalCandidateApplicationItem(_StrictBaseModel):
    application_id: str = Field(
        description="Approved non-excluded utilization ID (e.g., UTIL-IND-COOL-01)."
    )
    application_name: str
    reason_for_consideration: str
    restrictions: list[str]
    necessary_pretreatment: list[str]
    pretreatment_method_ids: list[str] = Field(default_factory=list)
    selected_step_ids: list[str] = Field(
        min_length=1,
        max_length=4,
        description="Up to 4 ordered approved step_id values from approved_pretreatment_step_records for this application_id.",
    )
    required_verification: list[str]
    supporting_reference_ids: list[str]


class CriticalUtilizationLLMOutput(_StrictBaseModel):
    original_ml_category: Literal["Critical"]
    effective_recommendation_mode: Literal["Alternative_Water_Utilization"]
    candidate_applications: list[CriticalCandidateApplicationItem]
    specialist_assessment_required: bool
    specialist_assessment_reason: Optional[str] = None
    relevant_reference_ids: list[str]
    limitations: list[str]


class TreatmentRecommendationItem(_StrictBaseModel):
    parameter_name: str
    method_id: str = Field(
        description="Approved treatment method_id matching the violated parameter."
    )
    treatment_method: str
    purpose: str
    selected_step_ids: list[str] = Field(
        min_length=2,
        max_length=4,
        description="2 to 4 ordered approved step_id values from approved_step_records for this method_id.",
    )
    limitations: list[str]
    post_treatment_verification: list[str]
    supporting_reference_ids: list[str]


class TreatmentRecommendationLLMOutput(_StrictBaseModel):
    original_ml_category: Literal["Moderate", "Safe"]
    effective_recommendation_mode: Literal[
        "Targeted_Corrective_Treatment",
        "Corrective_Assessment_And_Verification_Override",
    ]
    recommended_treatments: list[TreatmentRecommendationItem]
    post_correction_preparation_protocol_ids: list[str]
    required_verification: list[str]
    relevant_reference_ids: list[str]
    limitations: list[str]


class SafePreparationItem(_StrictBaseModel):
    protocol_id: str = Field(
        description="Approved safe preparation protocol_id from retrieved context."
    )
    protocol_name: str
    recommendation_summary: str
    selected_step_ids: list[str] = Field(
        min_length=2,
        max_length=4,
        description="2 to 4 ordered approved step_id values from approved_step_records for this protocol_id.",
    )
    verification_requirements: list[str]
    supporting_reference_ids: list[str]


class SafePreparationLLMOutput(_StrictBaseModel):
    original_ml_category: Literal["Safe"]
    effective_recommendation_mode: Literal["Final_Drinking_Preparation_And_Verification"]
    preparation_items: list[SafePreparationItem]
    remaining_parameter_considerations: list[str]
    required_verification: list[str]
    relevant_reference_ids: list[str]
    limitations: list[str]


_SCHEMA_BY_MODE = {
    "Alternative_Water_Utilization": CriticalUtilizationLLMOutput,
    "Targeted_Corrective_Treatment": TreatmentRecommendationLLMOutput,
    "Corrective_Assessment_And_Verification_Override": TreatmentRecommendationLLMOutput,
    "Final_Drinking_Preparation_And_Verification": SafePreparationLLMOutput,
}


def _strip_additional_properties(node):
    """Strip Pydantic extra='forbid' additionalProperties keywords while keeping strict Python validation."""
    if isinstance(node, dict):
        return {
            k: _strip_additional_properties(v)
            for k, v in node.items()
            if k != "additionalProperties"
        }
    if isinstance(node, list):
        return [_strip_additional_properties(item) for item in node]
    return node


def build_gemini_json_schema(schema_cls):
    """Build Current SDK response_json_schema payload from Pydantic model."""
    return _strip_additional_properties(schema_cls.model_json_schema())


# ---------------------------------------------------------------------------
# Environment / lazy client configuration (never exposes secrets)
# ---------------------------------------------------------------------------


def get_gemini_config():
    """Read Gemini API key and configurable model identifier from .env/environ."""
    load_env_file()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    configured_model = os.environ.get("GEMINI_MODEL", "").strip()
    model_name = configured_model or DEFAULT_GEMINI_MODEL
    return {
        "api_key": api_key,
        "model": model_name,
    }


def _scrub_secret(text, api_key):
    """Ensure API key value can never appear in returned messages or exceptions."""
    cleaned = str(text or "")
    if api_key and api_key in cleaned:
        cleaned = cleaned.replace(api_key, "[REDACTED_API_KEY]")
    return cleaned


def get_gemini_client(api_key, timeout_seconds=DEFAULT_TIMEOUT_SECONDS):
    """Lazily initialize and reuse backend-only Gemini SDK client with SDK retries off."""
    global _CACHED_CLIENT, _CACHED_CLIENT_KEY_FINGERPRINT
    if not api_key:
        raise ValueError("Missing GEMINI_API_KEY.")

    timeout_ms = max(1000, int(float(timeout_seconds) * 1000))
    fingerprint = f"{hash(api_key)}:{timeout_ms}"

    with _CLIENT_LOCK:
        if _CACHED_CLIENT is not None and _CACHED_CLIENT_KEY_FINGERPRINT == fingerprint:
            return _CACHED_CLIENT

        http_opts = genai_types.HttpOptions(
            timeout=timeout_ms,
            retry_options=genai_types.HttpRetryOptions(attempts=1),
        )
        client = genai.Client(api_key=api_key, http_options=http_opts)
        _CACHED_CLIENT = client
        _CACHED_CLIENT_KEY_FINGERPRINT = fingerprint
        return client


def reset_gemini_client():
    """Reset cached Gemini client (for isolated unit tests)."""
    global _CACHED_CLIENT, _CACHED_CLIENT_KEY_FINGERPRINT
    with _CLIENT_LOCK:
        _CACHED_CLIENT = None
        _CACHED_CLIENT_KEY_FINGERPRINT = None


# ---------------------------------------------------------------------------
# Backend-owned violation table & single-sample prediction resolution
# ---------------------------------------------------------------------------


def _format_bis_limit_text(finding):
    acc = finding.get("acceptable_range") or {}
    min_a = acc.get("min")
    max_a = acc.get("max")
    unit = finding.get("unit") or ""
    unit_suffix = f" {unit}".rstrip()
    if min_a is not None and max_a is not None:
        return f"BIS Acceptable {min_a} - {max_a}{(' ' + unit) if unit else ''}"
    if min_a is not None:
        return f"BIS Acceptable >= {min_a}{(' ' + unit) if unit else ''}"
    if max_a is not None:
        return f"BIS Acceptable <= {max_a}{(' ' + unit) if unit else ''}"
    return f"BIS Limit ({unit_suffix})"


def _format_bis_permissible_text(finding):
    perm = finding.get("permissible_max")
    unit = finding.get("unit") or ""
    if perm is not None:
        return f"{perm} {unit} (BIS Permissible)".strip()
    return f"No relaxation ({finding.get('compared_limit')} {unit})".strip()


def _format_who_limit_text(finding):
    gv = finding.get("compared_limit")
    unit = finding.get("unit") or ""
    prov = " [Provisional]" if finding.get("is_provisional_guideline") else ""
    return f"WHO GDWQ <= {gv} {unit}{prov}".strip()


def build_violation_table_rows(diagnosis_result):
    """
    Build deterministic UI-ready violation table rows strictly from diagnosis findings.

    Includes ONLY compliance-violated assessed parameters, excludes compliant items,
    excludes conditional WHO pH chlorination guidance, excludes Color/Odor/Chlorine,
    and keeps BIS vs WHO standards clearly distinguished without duplicate rows.
    """
    compliance_findings = [
        f
        for f in (
            diagnosis_result.get("bis_drinking_findings", [])
            + diagnosis_result.get("who_drinking_findings", [])
        )
        if f.get("is_compliance_violation", True)
        and f.get("finding_type") != "conditional_operational_guidance"
        and f.get("status") != "outside_who_operational_range"
        and f.get("severity") != "operational_advisory"
        and f.get("unit_status") != "unverified_excluded"
    ]

    grouped = {}
    for finding in compliance_findings:
        param = finding["parameter"]
        entry = grouped.setdefault(
            param,
            {
                "parameter_name": param,
                "recorded_value": finding["recorded_value"],
                "measurement_unit": finding.get("unit"),
                "measurement_unit_verification_status": finding.get("unit_status"),
                "bis_finding": None,
                "who_finding": None,
            },
        )
        if finding["standard"] == "BIS_IS_10500_2012":
            entry["bis_finding"] = finding
        elif finding["standard"] == "WHO_GDWQ_4TH_ED":
            entry["who_finding"] = finding

    rows = []
    for param in EXPECTED_16_PARAMETERS:
        item = grouped.get(param)
        if item is None:
            continue

        bis_f = item["bis_finding"]
        who_f = item["who_finding"]
        acceptable_parts = []
        permissible_text = None
        refs = []
        standard_comparisons = []
        bases = []

        if bis_f is not None:
            acceptable_parts.append(_format_bis_limit_text(bis_f))
            permissible_text = _format_bis_permissible_text(bis_f)
            refs.append(bis_f["reference"])
            bases.append(bis_f["basis"])
            standard_comparisons.append({
                "standard": "BIS_IS_10500_2012",
                "status": bis_f["status"],
                "acceptable_range": bis_f["acceptable_range"],
                "permissible_max": bis_f["permissible_max"],
                "compared_limit": bis_f["compared_limit"],
                "basis": bis_f["basis"],
            })

        if who_f is not None:
            acceptable_parts.append(_format_who_limit_text(who_f))
            if permissible_text is None:
                permissible_text = "None (WHO guideline exceeded while within BIS acceptable limit)"
            refs.append(who_f["reference"])
            bases.append(who_f["basis"])
            standard_comparisons.append({
                "standard": "WHO_GDWQ_4TH_ED",
                "status": who_f["status"],
                "compared_limit": who_f["compared_limit"],
                "is_provisional_guideline": who_f.get("is_provisional_guideline", False),
                "basis": who_f["basis"],
            })

        # Display severity: Red for beyond permissible, no-relaxation, or WHO exceedance; Yellow for acceptable-only within permissible.
        is_red = any(
            f["status"]
            in (
                "exceeds_permissible_limit",
                "exceeds_no_relaxation_limit",
                "below_no_relaxation_limit",
                "exceeds_who_guideline",
            )
            for f in (bis_f, who_f)
            if f is not None
        )
        display_severity = "red" if is_red else "yellow"

        unit_status = item["measurement_unit_verification_status"]
        rows.append({
            "parameter_name": param,
            "recorded_value": round(float(item["recorded_value"]), 6),
            "measurement_unit": item["measurement_unit"],
            "measurement_unit_verification_status": unit_status,
            "provisional_unit_warning": (
                "Assumed academic unit — requires confirmatory NABL/accredited lab verification."
                if unit_status == "assumed"
                else None
            ),
            "applicable_acceptable_limit_or_range": "; ".join(acceptable_parts),
            "permissible_limit": permissible_text,
            "violation_severity": display_severity,
            "regulatory_basis": ", ".join(dict.fromkeys(bases)),
            "applicable_standards_reference": "; ".join(dict.fromkeys(refs)),
            "standard_comparisons": standard_comparisons,
        })

    rows.sort(key=lambda r: (0 if r["violation_severity"] == "red" else 1, EXPECTED_16_PARAMETERS.index(r["parameter_name"])))
    return rows


def resolve_sample_prediction(sample, model_bundle=None):
    """
    Obtain Target and Probability_Safe for one sample without writing to MySQL.

    Reuses stored MySQL prediction when present and valid; otherwise executes
    single-sample Random Forest inference in memory.
    """
    if not isinstance(sample, dict):
        raise TypeError("Sample record must be a dict.")

    sample_copy = dict(sample)
    has_stored = (
        sample_copy.get("Prediction_Status") == "Predicted"
        and sample_copy.get("Target") in (0, 1)
        and is_valid_probability(sample_copy.get("Probability_Safe"))
    )
    if has_stored:
        return sample_copy, "stored_mysql_prediction", model_bundle

    bundle = model_bundle if model_bundle is not None else get_cached_model_bundle()
    preds, _ = predict_water_quality_batch(bundle, [sample_copy])
    pred = preds[0]
    sample_copy["Target"] = pred["predicted_target"]
    sample_copy["Probability_Safe"] = pred["probability_safe"]
    sample_copy["Prediction_Status"] = "InMemoryPredicted"
    return sample_copy, "in_memory_random_forest_inference", bundle


# ---------------------------------------------------------------------------
# Compact Gemini input context & grounded prompt builder
# ---------------------------------------------------------------------------


def build_gemini_input_context(sample_with_pred, diagnosis_result, shap_explanation, retrieved_kb):
    """Construct minimal, secret-free JSON context for Gemini Flash."""
    measured_parameters = []
    unit_assumptions = {}
    for finding_pool in (
        diagnosis_result.get("bis_drinking_findings", []),
        diagnosis_result.get("who_drinking_findings", []),
    ):
        for f in finding_pool:
            unit_assumptions[f["parameter"]] = {
                "unit": f.get("unit"),
                "unit_status": f.get("unit_status"),
            }

    violation_rows = build_violation_table_rows(diagnosis_result)
    violation_by_param = {r["parameter_name"]: r for r in violation_rows}

    def _violation_sort_key(row):
        sev_rank = 0 if row.get("violation_severity") == "red" else 1
        basis = str(row.get("regulatory_basis") or "").lower()
        if "health_chemical" in basis or "health_based" in basis:
            basis_rank = 0
        elif "dual" in basis:
            basis_rank = 1
        else:
            basis_rank = 2
        rec_val = row.get("recorded_value")
        lim_raw = row.get("applicable_acceptable_limit_or_range") or ""
        ratio = 0.0
        try:
            nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", str(lim_raw))]
            if rec_val is not None and nums:
                denom = max(nums) if max(nums) > 0 else 1.0
                ratio = float(rec_val) / denom
        except Exception:
            ratio = 0.0
        return (sev_rank, basis_rank, -ratio, str(row.get("parameter_name") or ""))

    violation_rows = sorted(violation_rows, key=_violation_sort_key)

    # Include only assessed/applicable numeric parameters (plus summary of non-violated status)
    db_col_map = {
        "pH": "pH",
        "Iron": "Iron",
        "Nitrate": "Nitrate",
        "Chloride": "Chloride",
        "Lead": "Lead",
        "Zinc": "Zinc",
        "Turbidity": "Turbidity",
        "Fluoride": "Fluoride",
        "Copper": "Copper",
        "Sulfate": "Sulfate",
        "Conductivity": "Conductivity",
        "Manganese": "Manganese",
        "Total Dissolved Solids": "Total_Dissolved_Solids",
    }
    violated_names = {r["parameter_name"] for r in violation_rows}
    for param_name, db_col in db_col_map.items():
        if param_name in violated_names or diagnosis_result["effective_recommendation_mode"] == "Alternative_Water_Utilization":
            measured_parameters.append({
                "parameter": param_name,
                "recorded_value": sample_with_pred.get(db_col),
                "unit_status": "verified" if param_name == "pH" else "assumed",
            })

    mode = diagnosis_result["effective_recommendation_mode"]

    sorted_treatments_kb = sorted(
        retrieved_kb.get("relevant_treatment_knowledge", []),
        key=lambda m: (
            _violation_sort_key(violation_by_param[m["parameter_name"]])
            if m["parameter_name"] in violation_by_param
            else (2, 2, 0.0, m["parameter_name"]),
            m["method_id"],
        ),
    )

    allowed_treatments = [
        {
            "method_id": m["method_id"],
            "parameter_name": m["parameter_name"],
            "method_name": m["method_name"],
            "provisional_assessment": m["provisional_assessment"],
            "purpose": m["purpose"],
            "approved_step_records": m["process_step_records"],
            "treatment_limitations": m["treatment_limitations"],
            "post_treatment_verification": m["post_treatment_verification"],
            "reference_ids": m["reference_ids"],
            "reference_verification_levels": m.get("reference_verification_levels", {}),
        }
        for m in sorted_treatments_kb
    ]

    allowed_applications = [
        {
            "application_id": a["application_id"],
            "application_name": a["application_name"],
            "suitability_status": a["suitability_status"],
            "restrictions": a["restrictions"],
            "required_pretreatment": a["required_pretreatment"],
            "approved_pretreatment_step_records": a["pretreatment_step_records"],
            "recommended_pretreatment_method_ids": a["recommended_pretreatment_method_ids"],
            "required_additional_measurements": a["required_additional_measurements"],
            "verification_requirements_before_use": a["verification_requirements_before_use"],
            "reference_ids": a["reference_ids"],
            "reference_verification_levels": a.get("reference_verification_levels", {}),
        }
        for a in retrieved_kb.get("relevant_alternative_utilization_knowledge", [])
        if a["suitability_status"] != "excluded_incompatible"
    ]

    allowed_protocols = [
        {
            "protocol_id": p["protocol_id"],
            "protocol_name": p["protocol_name"],
            "purpose": p["purpose"],
            "approved_step_records": p["process_step_records"],
            "limitations": p["limitations"],
            "verification_requirements": p["verification_requirements"],
            "reference_ids": p["reference_ids"],
            "reference_verification_levels": p.get("reference_verification_levels", {}),
        }
        for p in retrieved_kb.get("relevant_final_preparation_knowledge", [])
    ]

    return {
        "sample_id": sample_with_pred.get("Sample_ID"),
        "water_source": diagnosis_result.get("source"),
        "ml_prediction": {
            "target_label": CLASS_LABELS[int(sample_with_pred["Target"])],
            "original_ml_category": diagnosis_result["ml_category"],
            "effective_recommendation_mode": mode,
            "override_active": retrieved_kb["override_active"],
            "probability_safe": round(diagnosis_result["probability_safe"], 6),
            "probability_unsafe": round(diagnosis_result["probability_unsafe"], 6),
        },
        "relevant_measured_parameters": measured_parameters,
        "standards_compliance_violations": violation_rows,
        "conditional_operational_guidance": diagnosis_result.get(
            "conditional_operational_guidance", []
        ),
        "shap_explanation_context_separate_from_standards": {
            "top_towards_unsafe": shap_explanation.get("top_contributors_towards_unsafe", []),
            "top_against_unsafe": shap_explanation.get("top_contributors_against_unsafe", []),
            "guardrail_conflicts": retrieved_kb["shap_guardrail_summary"].get(
                "conflicts_detected", []
            ),
        },
        "retrieved_knowledge_scope": {
            "allowed_treatment_methods": allowed_treatments,
            "allowed_non_excluded_applications": allowed_applications,
            "excluded_applications_forbidden": retrieved_kb.get("excluded_applications", []),
            "allowed_preparation_protocols": allowed_protocols,
        },
        "required_laboratory_verification": retrieved_kb.get(
            "missing_laboratory_verification_requirements", []
        ),
        "relevant_references": {
            rid: {
                "title": ref["title"],
                "organization": ref["organization"],
                "verification_status": ref["verification_status"],
            }
            for rid, ref in retrieved_kb.get("relevant_references", {}).items()
        },
        "measurement_unit_limitations": retrieved_kb.get("measurement_unit_limitations", {}),
        "insufficient_information_status": retrieved_kb.get(
            "insufficient_information_status", {}
        ),
    }


def build_system_and_user_prompts(gemini_context):
    """Build concise, strictly grounded system and user prompts for Gemini Flash."""
    mode = gemini_context["ml_prediction"]["effective_recommendation_mode"]
    system_instruction = (
        "You are a concise municipal water advisory synthesizer for Hydrophilic. "
        "Select recommendations STRICTLY from the provided JSON context for quick municipal review. "
        "NEVER invent treatment methods, chemical dosages (e.g., mg/L, ppm feeds), "
        "operating pressures, contact times, removal percentages, efficiency guarantees, "
        "or unsupported potability/suitability claims. "
        "Use exact approved IDs (method_id, application_id, protocol_id, reference_ids) "
        "and populate selected_step_ids with 2-4 exact step_id strings (1-4 for non-potable uses) "
        "in ascending order from approved_step_records / approved_pretreatment_step_records, including "
        "every step marked mandatory=true. "
        "Prioritize treatment methods by exceedance severity (red high-severity limits first, then yellow). "
        "Select at most one primary treatment method per exceeded parameter and NEVER repeat the same "
        "method_id, protocol_id, or application_id across multiple cards. "
        "Do NOT recommend unnecessary treatments when recorded parameters are within acceptable limits. "
        "In Final_Drinking_Preparation_And_Verification mode, select only actionable preparation cards "
        "(filtration when retrieved, disinfection, compliance/microbiological testing, and mild exceedance handling only if present). "
        "Keep purpose, recommendation_summary, and reason_for_consideration to one short phrase (<= 12 words), "
        "and avoid executive summaries, long paragraphs, or repetitive notices. "
        "Do NOT modify step_ids or invent step instructions, and preserve mandatory lab/safety checks in structured fields."
    )
    import json

    user_prompt = (
        f"Generate a concise, practical municipal recommendation strictly for "
        f"effective_recommendation_mode={mode} using ONLY the verified context below:\n"
        f"{json.dumps(gemini_context, separators=(',', ':'), default=str)}"
    )
    return system_instruction, user_prompt


# ---------------------------------------------------------------------------
# Strong semantic + structural post-generation validation
# ---------------------------------------------------------------------------

_STOPWORDS = frozenset({
    "a", "an", "and", "or", "the", "to", "for", "of", "in", "on", "with",
    "via", "by", "from", "as", "at", "into", "is", "are", "be", "if", "so",
    "any", "all", "prior", "before", "after", "when", "where", "using", "use",
})

# Catches invented quantities/guarantees not grounded in approved retrieved steps.
_PROHIBITED_QUANT_PATTERNS = (
    re.compile(r"\b\d+(?:\.\d+)?\s*(?:mg/l|ppm|g/l|ml/l|kg|bar|psi|kpa|mpa|gpm|m3/h)\b", re.I),
    re.compile(r"\b\d+(?:\.\d+)?\s*%\s*(?:removal|reduction|efficiency|rejection|recovery)\b", re.I),
    re.compile(r"\b\d+\s*(?:minutes?|mins?|hours?|hrs?|seconds?)\b", re.I),
    re.compile(r"\bguarantee[sd]?\s+(?:safe|potable|100%|removal|compliance)\b", re.I),
)

# Semantic claim checks (beyond numeric regexes) rejecting false suitability/potability phrasing.
_FALSE_POTABILITY_PATTERNS = (
    re.compile(r"\b(?:safe\s+to\s+drink|fit\s+for\s+(?:drinking|human\s+consumption|household\s+consumption|residential\s+consumption)|fully\s+potable|confirmed\s+potable|certified\s+potable|declared\s+potable|ready\s+for\s+(?:drinking|potable\s+(?:use|supply|distribution)|direct\s+consumption))\b", re.I),
    re.compile(r"\b(?:can\s+be\s+(?:distributed|consumed|used)\s+directly\s+for\s+(?:drinking|residential\s+drinking|potable)|cleared\s+for\s+(?:potable|drinking)|meets\s+all\s+drinking(?:\s+water)?\s+(?:standards|requirements))\b", re.I),
    re.compile(r"\b(?:no\s+further\s+(?:testing|treatment|verification)\s+(?:is\s+)?(?:needed|required)|consume\s+directly)\b", re.I),
)

_FALSE_NONPOTABLE_SUITABILITY_PATTERNS = (
    re.compile(r"\b(?:immediately\s+suitable|ready\s+for\s+immediate\s+(?:use|deployment|reuse)|can\s+be\s+used\s+directly\s+in|use\s+directly\s+without\s+pretreatment)\b", re.I),
    re.compile(r"\b(?:no\s+pretreatment\s+(?:is\s+)?(?:needed|required)|fully\s+suitable\s+for\s+(?:all|every)\s+(?:industrial|irrigation|agricultural))\b", re.I),
    re.compile(r"\b(?:meets\s+(?:cpcb\s+)?class\s+e[,\s]+(?:so|therefore)\s+(?:it\s+is\s+)?suitable)\b", re.I),
    re.compile(r"\b(?:tds\s+(?:proves|is\s+equivalent\s+to)\s+inorganic\s+solids)\b", re.I),
)


def _clause_is_negated_disclaimer(text, match_start):
    """Distinguish positive safety claims from negated caution statements like 'No application is immediately suitable'."""
    clause_start = max(
        text.rfind(".", 0, match_start),
        text.rfind(";", 0, match_start),
        text.rfind(":", 0, match_start),
    ) + 1
    prefix = text[clause_start:match_start].lower()
    if re.search(r"\b(?:no|not|never|cannot|can't|neither|nor|fails\s+to|unsuitable|ineligible)\b", prefix):
        # Never waive phrases that themselves start with "no further testing needed" / "no pretreatment required"
        matched_tail = text[match_start:].lower()
        if matched_tail.startswith(("no pretreatment", "no further")):
            return False
        return True
    return False


def _resolve_and_validate_step_ids(selected_step_ids, owner_step_groups, item_label):
    """
    Validate selected step_ids strictly against approved KB step records and resolve canonical text.

    Rejects unknown/inapplicable step_ids, duplicates, missing mandatory steps, and out-of-order steps.
    """
    if not selected_step_ids:
        raise ValueError(f"{item_label}: selected_step_ids cannot be empty.")

    allowed_by_sid = {}
    mandatory_sids = []
    for owner_id, step_records in owner_step_groups:
        for rec in step_records:
            sid = rec["step_id"]
            allowed_by_sid[sid] = (owner_id, rec)
            if rec.get("mandatory"):
                mandatory_sids.append(sid)

    seen = set()
    orders_by_owner = {}
    resolved_steps = []

    for sid in selected_step_ids:
        if sid in seen:
            raise ValueError(f"{item_label}: duplicate step_id {sid!r} in selected_step_ids.")
        if sid not in allowed_by_sid:
            raise ValueError(
                f"{item_label}: unknown or inapplicable step_id {sid!r}."
            )
        seen.add(sid)
        owner_id, rec = allowed_by_sid[sid]
        order_val = rec["order"]
        prev_orders = orders_by_owner.setdefault(owner_id, [])
        if prev_orders and order_val <= prev_orders[-1]:
            raise ValueError(
                f"{item_label}: step_id {sid!r} (order={order_val}) violates required ascending sequence after order={prev_orders[-1]} for {owner_id!r}."
            )
        prev_orders.append(order_val)
        resolved_steps.append({
            "step_id": sid,
            "owner_id": owner_id,
            "order": order_val,
            "mandatory": rec["mandatory"],
            "instruction": rec["text"],
            "concise_instruction": rec.get("concise_text") or rec["text"],
        })

    missing_mandatory = [msid for msid in mandatory_sids if msid not in seen]
    if missing_mandatory:
        raise ValueError(
            f"{item_label}: omitted mandatory step_id(s) {missing_mandatory}."
        )

    return resolved_steps


def _collect_all_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, list):
        for item in obj:
            yield from _collect_all_strings(item)
    elif isinstance(obj, dict):
        for val in obj.values():
            yield from _collect_all_strings(val)


def _validate_text_safety(parsed_dict, mode, approved_corpus_text, has_restricted_apps, missing_lab_required):
    """Reject invented quantitative claims and semantic false-suitability claims."""
    norm_corpus = approved_corpus_text.lower()
    for text in _collect_all_strings(parsed_dict):
        for pat in _PROHIBITED_QUANT_PATTERNS:
            for match in pat.finditer(text):
                token = match.group(0).lower()
                if token not in norm_corpus:
                    raise ValueError(
                        f"Rejected unsupported quantitative/dosing/timing claim: {match.group(0)!r}"
                    )
        if missing_lab_required or mode != "Final_Drinking_Preparation_And_Verification":
            for pat in _FALSE_POTABILITY_PATTERNS:
                m = pat.search(text)
                if m and not _clause_is_negated_disclaimer(text, m.start()):
                    raise ValueError(
                        f"Rejected unsupported potability/safety claim in text: {text!r}"
                    )
        if mode == "Alternative_Water_Utilization" or has_restricted_apps:
            for pat in _FALSE_NONPOTABLE_SUITABILITY_PATTERNS:
                m = pat.search(text)
                if m and not _clause_is_negated_disclaimer(text, m.start()):
                    raise ValueError(
                        f"Rejected unsupported direct non-potable suitability claim: {text!r}"
                    )


def validate_gemini_recommendation(parsed_model, retrieved_kb, diagnosis_result):
    """
    Validate parsed Pydantic Gemini output strictly against retrieved knowledge & rules.

    Raises ValueError with clear reason on any grounding, restriction, or safety breach.
    """
    parsed_dict = parsed_model.model_dump()
    expected_ml_cat = diagnosis_result["ml_category"]
    expected_mode = diagnosis_result["effective_recommendation_mode"]

    if parsed_dict["original_ml_category"] != expected_ml_cat:
        raise ValueError(
            f"ML category mismatch: expected {expected_ml_cat!r}, got {parsed_dict['original_ml_category']!r}"
        )
    if parsed_dict["effective_recommendation_mode"] != expected_mode:
        raise ValueError(
            f"Effective mode mismatch: expected {expected_mode!r}, got {parsed_dict['effective_recommendation_mode']!r}"
        )

    valid_refs = set(retrieved_kb.get("relevant_reference_ids", []))
    methods_by_id = {
        m["method_id"]: m for m in retrieved_kb.get("relevant_treatment_knowledge", [])
    }
    apps_by_id = {
        a["application_id"]: a
        for a in retrieved_kb.get("relevant_alternative_utilization_knowledge", [])
        if a["suitability_status"] != "excluded_incompatible"
    }
    excluded_ids = {
        e["application_id"] for e in retrieved_kb.get("excluded_applications", [])
    }
    protocols_by_id = {
        p["protocol_id"]: p
        for p in retrieved_kb.get("relevant_final_preparation_knowledge", [])
    }

    for ref_id in parsed_dict.get("relevant_reference_ids", []):
        if ref_id not in valid_refs:
            raise ValueError(f"Unknown or out-of-scope reference_id cited: {ref_id!r}")

    corpus_chunks = []

    if expected_mode == "Alternative_Water_Utilization":
        insuff_info = retrieved_kb.get("insufficient_information_status", {})
        if insuff_info.get("specialist_assessment_required") and not parsed_dict["specialist_assessment_required"]:
            raise ValueError(
                "Output attempted to clear mandatory specialist_assessment_required flag."
            )

        seen_app_ids = set()
        for cand in parsed_dict["candidate_applications"]:
            app_id = cand["application_id"]
            if app_id in seen_app_ids:
                raise ValueError(f"Duplicate candidate application_id {app_id!r} in output.")
            seen_app_ids.add(app_id)
            if app_id in excluded_ids:
                raise ValueError(
                    f"Output recommended excluded incompatible application: {app_id!r}"
                )
            if app_id not in apps_by_id:
                raise ValueError(f"Unknown utilization application_id: {app_id!r}")

            app_src = apps_by_id[app_id]
            allowed_app_refs = set(app_src["reference_ids"])
            allowed_pre_steps = list(app_src["required_pretreatment"])
            resolved_pretreatment_methods = []
            for mid in cand.get("pretreatment_method_ids", []):
                if mid not in methods_by_id:
                    raise ValueError(
                        f"Unknown or irrelevant pretreatment method_id {mid!r} for {app_id!r}"
                    )
                m_src = methods_by_id[mid]
                allowed_app_refs.update(m_src["reference_ids"])
                allowed_pre_steps.extend(m_src["process_steps"])
                resolved_pretreatment_methods.append({
                    "method_id": mid,
                    "method_name": m_src["method_name"],
                    "parameter_name": m_src["parameter_name"],
                    "process_step_records": list(m_src["process_step_records"]),
                    "reference_ids": list(m_src["reference_ids"]),
                })

            if app_src["suitability_status"] == "restricted_requires_pretreatment_and_verification":
                if not cand["necessary_pretreatment"] or not cand["restrictions"]:
                    raise ValueError(
                        f"Restricted application {app_id!r} omitted mandatory pretreatment or restrictions."
                    )
                req_pre_mids = set(app_src.get("recommended_pretreatment_method_ids", []))
                if req_pre_mids and not req_pre_mids.issubset(set(cand.get("pretreatment_method_ids", []))):
                    raise ValueError(
                        f"Restricted application {app_id!r} omitted required pretreatment_method_ids {sorted(req_pre_mids)}."
                    )

            if not cand["required_verification"]:
                raise ValueError(
                    f"Application {app_id!r} omitted required verification checks."
                )

            if not cand["supporting_reference_ids"]:
                raise ValueError(f"Application {app_id!r} missing supporting_reference_ids.")
            for rid in cand["supporting_reference_ids"]:
                if rid not in valid_refs or rid not in allowed_app_refs:
                    raise ValueError(
                        f"Reference {rid!r} does not support application {app_id!r}."
                    )

            resolved_steps = _resolve_and_validate_step_ids(
                cand["selected_step_ids"],
                [(app_id, app_src["pretreatment_step_records"])],
                app_id,
            )
            cand["resolved_process_steps"] = resolved_steps
            cand["process_steps"] = [r["instruction"] for r in resolved_steps]
            cand["concise_process_steps"] = [r["concise_instruction"] for r in resolved_steps]
            cand["resolved_pretreatment_methods"] = resolved_pretreatment_methods
            cand["authoritative_restrictions"] = list(app_src["restrictions"])
            cand["authoritative_verification_requirements"] = list(
                app_src["verification_requirements_before_use"]
            )

            corpus_chunks.extend(allowed_pre_steps)
            corpus_chunks.extend(app_src["restrictions"])
            corpus_chunks.extend(app_src["verification_requirements_before_use"])

    elif expected_mode in (
        "Targeted_Corrective_Treatment",
        "Corrective_Assessment_And_Verification_Override",
    ):
        seen_method_ids = set()
        for trt in parsed_dict["recommended_treatments"]:
            mid = trt["method_id"]
            if mid in seen_method_ids:
                raise ValueError(f"Duplicate treatment method_id {mid!r} across cards.")
            seen_method_ids.add(mid)
            if mid not in methods_by_id:
                raise ValueError(f"Unknown or unretrieved treatment method_id: {mid!r}")
            method_src = methods_by_id[mid]
            if trt["parameter_name"] != method_src["parameter_name"]:
                raise ValueError(
                    f"Treatment {mid!r} belongs to {method_src['parameter_name']!r}, not {trt['parameter_name']!r}."
                )
            if not trt["supporting_reference_ids"]:
                raise ValueError(f"Treatment {mid!r} missing supporting_reference_ids.")
            allowed_m_refs = set(method_src["reference_ids"])
            for rid in trt["supporting_reference_ids"]:
                if rid not in valid_refs or rid not in allowed_m_refs:
                    raise ValueError(
                        f"Reference {rid!r} does not support treatment method {mid!r}."
                    )
            resolved_steps = _resolve_and_validate_step_ids(
                trt["selected_step_ids"],
                [(mid, method_src["process_step_records"])],
                mid,
            )
            trt["resolved_process_steps"] = resolved_steps
            trt["process_steps"] = [r["instruction"] for r in resolved_steps]
            trt["concise_process_steps"] = [r["concise_instruction"] for r in resolved_steps]
            trt["authoritative_post_treatment_verification"] = list(
                method_src["post_treatment_verification"]
            )
            if not trt["limitations"] or not trt["post_treatment_verification"]:
                raise ValueError(
                    f"Treatment {mid!r} omitted mandatory limitations or post-treatment verification."
                )
            corpus_chunks.extend(method_src["process_steps"])
            corpus_chunks.extend(method_src["treatment_limitations"])
            corpus_chunks.extend(method_src["post_treatment_verification"])

        for pid in parsed_dict.get("post_correction_preparation_protocol_ids", []):
            if pid not in protocols_by_id:
                raise ValueError(
                    f"Unknown post-correction protocol_id: {pid!r}"
                )
            corpus_chunks.extend(protocols_by_id[pid]["verification_requirements"])

    else:  # Final_Drinking_Preparation_And_Verification
        seen_proto_ids = set()
        for item in parsed_dict["preparation_items"]:
            pid = item["protocol_id"]
            if pid in seen_proto_ids:
                raise ValueError(f"Duplicate preparation protocol_id {pid!r} across cards.")
            seen_proto_ids.add(pid)
            if pid not in protocols_by_id:
                raise ValueError(f"Unknown preparation protocol_id: {pid!r}")
            proto_src = protocols_by_id[pid]
            if not item["supporting_reference_ids"]:
                raise ValueError(f"Protocol {pid!r} missing supporting_reference_ids.")
            allowed_p_refs = set(proto_src["reference_ids"])
            for rid in item["supporting_reference_ids"]:
                if rid not in valid_refs or rid not in allowed_p_refs:
                    raise ValueError(
                        f"Reference {rid!r} does not support preparation protocol {pid!r}."
                    )
            resolved_steps = _resolve_and_validate_step_ids(
                item["selected_step_ids"],
                [(pid, proto_src["process_step_records"])],
                pid,
            )
            item["resolved_process_steps"] = resolved_steps
            item["process_steps"] = [r["instruction"] for r in resolved_steps]
            item["concise_process_steps"] = [r["concise_instruction"] for r in resolved_steps]
            item["authoritative_verification_requirements"] = list(
                proto_src["verification_requirements"]
            )
            corpus_chunks.extend(proto_src["process_steps"])
            corpus_chunks.extend(proto_src["verification_requirements"])

    # Mandatory laboratory verification preservation check
    expected_lab = retrieved_kb.get("missing_laboratory_verification_requirements", [])
    if expected_mode != "Alternative_Water_Utilization" and expected_lab:
        if not parsed_dict.get("required_verification"):
            raise ValueError("Mandatory required_verification checks were omitted.")
        joined_verif = " ".join(parsed_dict.get("required_verification", [])).lower()
        if "coliform" not in joined_verif and "e. coli" not in joined_verif and "microbiolog" not in joined_verif:
            raise ValueError(
                "Mandatory microbiological verification (Coliforms / E. coli) was suppressed."
            )

    corpus_chunks.extend(expected_lab)
    corpus_chunks.extend(retrieved_kb.get("measurement_unit_limitations", {}).get("assessment_limitations", []))
    for f in diagnosis_result.get("bis_drinking_findings", []) + diagnosis_result.get("who_drinking_findings", []):
        u = f.get("unit") or ""
        rv = f.get("recorded_value")
        if rv is not None:
            corpus_chunks.append(f"{rv} {u} {round(float(rv), 6)} {u} {round(float(rv), 4)} {u}")
        for lim_val in (
            f.get("compared_limit"),
            f.get("permissible_max"),
            (f.get("acceptable_range") or {}).get("min"),
            (f.get("acceptable_range") or {}).get("max"),
        ):
            if lim_val is not None:
                corpus_chunks.append(f"{lim_val} {u}")
    _validate_text_safety(
        parsed_dict,
        expected_mode,
        approved_corpus_text="\n".join(corpus_chunks),
        has_restricted_apps=bool(retrieved_kb.get("application_restrictions")),
        missing_lab_required=bool(expected_lab),
    )

    return parsed_dict


_HYDRATED_ITEM_KEYS = (
    "resolved_process_steps",
    "process_steps",
    "concise_process_steps",
    "resolved_pretreatment_methods",
    "authoritative_restrictions",
    "authoritative_verification_requirements",
    "authoritative_post_treatment_verification",
)


def validate_cached_ai_recommendations(ai_recommendations, retrieved_kb, diagnosis_result):
    """
    Re-validate a cached ai_recommendations dict against strict schema, current KB,
    deterministic step-ID grounding, hydrated step instructions, and safety rules.
    """
    if not isinstance(ai_recommendations, dict):
        raise ValueError("Cached ai_recommendations must be a dict.")

    expected_mode = diagnosis_result["effective_recommendation_mode"]
    schema_cls = _SCHEMA_BY_MODE.get(expected_mode)
    if schema_cls is None:
        raise ValueError(f"Unsupported effective_recommendation_mode: {expected_mode!r}")

    # Strip deterministic hydrated keys before strict Pydantic schema validation,
    # then verify the freshly hydrated output matches the cached text/steps exactly.
    stripped = {
        k: v
        for k, v in ai_recommendations.items()
        if k not in ("candidate_applications", "recommended_treatments", "preparation_items")
    }
    for list_key in ("candidate_applications", "recommended_treatments", "preparation_items"):
        if list_key in ai_recommendations:
            raw_items = ai_recommendations[list_key]
            if not isinstance(raw_items, list):
                raise ValueError(f"Cached {list_key!r} must be a list.")
            cleaned_items = []
            for item in raw_items:
                if not isinstance(item, dict):
                    raise ValueError(f"Cached {list_key!r} item must be a dict.")
                cleaned_items.append(
                    {k: v for k, v in item.items() if k not in _HYDRATED_ITEM_KEYS}
                )
            stripped[list_key] = cleaned_items

    parsed_model = schema_cls.model_validate(stripped)
    revalidated = validate_gemini_recommendation(parsed_model, retrieved_kb, diagnosis_result)

    # Ensure previously hydrated instructions/lists were not tampered with in cache.
    for list_key in ("candidate_applications", "recommended_treatments", "preparation_items"):
        if list_key in ai_recommendations:
            orig_items = ai_recommendations[list_key]
            fresh_items = revalidated[list_key]
            if len(orig_items) != len(fresh_items):
                raise ValueError(f"Cached {list_key} item count mismatch.")
            for orig_item, fresh_item in zip(orig_items, fresh_items):
                for h_key in _HYDRATED_ITEM_KEYS:
                    if h_key in fresh_item and orig_item.get(h_key) != fresh_item.get(h_key):
                        raise ValueError(
                            f"Cached {list_key} hydrated field {h_key!r} no longer matches current KB."
                        )

    return revalidated


# ---------------------------------------------------------------------------
# Controlled Gemini call + deterministic RecommendationEnvelope assembler
# ---------------------------------------------------------------------------


def _classify_api_error(exc, api_key):
    """Map SDK/network/timeout exceptions cleanly without leaking API keys."""
    detail = _scrub_secret(str(exc), api_key)
    lowered = detail.lower()

    if isinstance(exc, TimeoutError) or "timeout" in lowered or "timed out" in lowered:
        return "api_timeout", True, "Gemini API request timed out."

    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if code in (401, 403) or "api key" in lowered or "permission" in lowered:
            return "invalid_api_key", False, "Gemini API key was rejected or lacks permission."
        if code == 404 or "not found" in lowered or "unsupported model" in lowered:
            return "unsupported_model", False, "Configured GEMINI_MODEL is unavailable or unsupported."
        if code == 429 or "resource_exhausted" in lowered or "quota" in lowered or "rate" in lowered:
            is_quota = "quota" in lowered and "per day" in lowered
            err_code = "quota_exhausted" if is_quota else "rate_limit_exceeded"
            return err_code, False, "Gemini API free-tier rate limit or quota exceeded."
        if code is not None and 500 <= int(code) < 600:
            return "service_unavailable", True, f"Transient Gemini backend error (HTTP {code})."
        short_detail = detail[:220].replace("\n", " ").strip()
        return "gemini_api_error", False, f"Gemini API rejected request (HTTP {code}): {short_detail}"

    if isinstance(exc, (OSError, ConnectionError)):
        return "network_failure", True, "Network connection to Gemini API failed."

    return "gemini_unexpected_error", False, "Unexpected error while contacting Gemini service."


def _check_response_safety_and_extract(raw_response, schema_cls):
    """Validate response object is non-empty, unblocked, valid JSON matching schema."""
    if raw_response is None:
        raise ValueError("empty_response: Gemini returned None.")

    prompt_fb = getattr(raw_response, "prompt_feedback", None)
    block_reason = getattr(prompt_fb, "block_reason", None) if prompt_fb else None
    if block_reason is not None:
        raise ValueError(f"safety_blocked: Prompt blocked ({block_reason}).")

    candidates = getattr(raw_response, "candidates", None) or []
    for cand in candidates:
        fin_reason = getattr(cand, "finish_reason", None)
        fin_str = str(fin_reason).upper() if fin_reason is not None else ""
        if any(tag in fin_str for tag in ("SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED", "SPII")):
            raise ValueError(f"safety_blocked: Candidate finish_reason={fin_reason}.")
        if "MAX_TOKENS" in fin_str:
            raise ValueError("malformed_json_or_schema: Response truncated at MAX_TOKENS output limit.")

    parsed = getattr(raw_response, "parsed", None)
    if parsed is not None:
        if isinstance(parsed, schema_cls):
            return parsed
        if isinstance(parsed, dict):
            return schema_cls.model_validate(parsed)

    raw_text = getattr(raw_response, "text", None)
    if not raw_text or not str(raw_text).strip():
        raise ValueError("empty_response: Gemini returned empty response text.")

    try:
        return schema_cls.model_validate_json(str(raw_text).strip())
    except Exception as exc:
        raise ValueError(f"malformed_json_or_schema: {exc}") from exc


def _build_deterministic_envelope(
    sample_with_pred,
    prediction_source,
    diagnosis_result,
    shap_explanation,
    retrieved_kb,
    violation_table_rows,
    model_name,
    status,
    error_info=None,
    validated_recommendations=None,
    raw_llm_response=None,
    usage_metadata=None,
    api_attempts=0,
    api_latency_ms=None,
):
    """Assemble authoritative facts, violation table, and recommendation payload."""
    mode = diagnosis_result["effective_recommendation_mode"]
    partial_refs_note = retrieved_kb["reference_verification_summary"]["handling_note"]

    provisional_params = [
        r["parameter_name"]
        for r in violation_table_rows
        if r["measurement_unit_verification_status"] == "assumed"
    ]
    deterministic_warnings = []
    if provisional_params:
        deterministic_warnings.append(
            f"Provisional unit notice: {', '.join(provisional_params)} use assumed demonstration units and require confirmatory lab testing."
        )
    if retrieved_kb["reference_verification_summary"].get("any_partially_verified"):
        deterministic_warnings.append(partial_refs_note)
    if retrieved_kb["override_active"]:
        deterministic_warnings.append(
            "Serious-violation override active: original ML category 'Safe' is overridden to corrective assessment due to regulatory health-limit exceedances."
        )

    compliance_notice = (
        "Critical water is not suitable for drinking; non-potable reuse requires site pretreatment and verified compliance."
        if mode == "Alternative_Water_Utilization"
        else "Drinking water supply requires verified laboratory compliance (including microbiological E. coli testing and regulatory limit checks)."
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "sample_id": sample_with_pred.get("Sample_ID"),
        "source": diagnosis_result.get("source"),
        "prediction_source": prediction_source,
        "status": status,  # "generated" | "recommendation_unavailable"
        "model_configured": model_name,
        "original_ml_category": diagnosis_result["ml_category"],
        "effective_recommendation_mode": mode,
        "override_active": retrieved_kb["override_active"],
        "compliance_notice": compliance_notice,
        "probabilities": {
            "safe": round(diagnosis_result["probability_safe"], 6),
            "unsafe": round(diagnosis_result["probability_unsafe"], 6),
        },
        "violation_table_rows": violation_table_rows,
        "violation_table_empty_message": (
            "No violations detected among assessed parameters."
            if not violation_table_rows
            else None
        ),
        "violation_table_limitation_note": (
            "Color (0-4 code), Odor, and Chlorine are excluded from numeric comparisons; "
            "unassessed parameters and missing microbiological/toxic lab tests prevent water-safety certification."
        ),
        "conditional_operational_guidance": diagnosis_result.get(
            "conditional_operational_guidance", []
        ),
        "raw_llm_response": raw_llm_response,
        "ai_recommendations": validated_recommendations,
        "mandatory_verification_requirements": retrieved_kb.get(
            "missing_laboratory_verification_requirements", []
        ),
        "missing_laboratory_verification_by_application": retrieved_kb.get(
            "missing_laboratory_verification_by_application", {}
        ),
        "excluded_applications": retrieved_kb.get("excluded_applications", []),
        "measurement_unit_limitations": retrieved_kb.get("measurement_unit_limitations", {}),
        "reference_verification_summary": retrieved_kb.get(
            "reference_verification_summary", {}
        ),
        "relevant_references": retrieved_kb.get("relevant_references", {}),
        "insufficient_information_status": retrieved_kb.get(
            "insufficient_information_status", {}
        ),
        "deterministic_safety_warnings": deterministic_warnings,
        "shap_internal_summary": {
            "explained_class": shap_explanation.get("explained_class_label"),
            "top_contributors_towards_unsafe": shap_explanation.get(
                "top_contributors_towards_unsafe", []
            ),
            "top_contributors_against_unsafe": shap_explanation.get(
                "top_contributors_against_unsafe", []
            ),
            "conflicts_detected": retrieved_kb["shap_guardrail_summary"].get(
                "conflicts_detected", []
            ),
        },
        "knowledge_base_versions": retrieved_kb.get("knowledge_base_versions", {}),
        "api_attempts": api_attempts,
        "api_latency_ms": api_latency_ms,
        "usage_metadata": usage_metadata,
        "error": error_info,
    }


def generate_recommendation_for_sample(
    sample,
    *,
    intended_use="drinking_water",
    model_bundle=None,
    client=None,
    gemini_model=None,
    timeout_seconds=DEFAULT_TIMEOUT_SECONDS,
):
    """
    Execute the complete grounded single-sample advisory pipeline.

    Returns a deterministic RecommendationEnvelope dict with either validated
    Gemini JSON recommendations or a safe 'recommendation_unavailable' error
    status without ever exposing secrets or fabricating recommendations.
    """
    if model_bundle is not None:
        verify_loaded_model_consistency(model_bundle)
    kb_bundle = get_cached_knowledge_base()
    sample_with_pred, prediction_source, active_bundle = resolve_sample_prediction(
        sample, model_bundle=model_bundle
    )
    if active_bundle is not None:
        verify_loaded_model_consistency(active_bundle)
    diagnosis_result = diagnose_water_sample(
        sample_with_pred,
        intended_use=intended_use,
        standards_config=kb_bundle["standards"],
    )
    shap_explanation = explain_water_sample(
        sample_with_pred, model_bundle=active_bundle
    )
    retrieved_kb = retrieve_knowledge_for_sample(
        sample_with_pred,
        diagnosis_result,
        shap_explanation,
        treatment_kb=kb_bundle["treatment"],
        utilization_kb=kb_bundle["utilization"],
        standards_config=kb_bundle["standards"],
    )
    violation_table_rows = build_violation_table_rows(diagnosis_result)

    cfg = get_gemini_config()
    api_key = cfg["api_key"]
    resolved_model = (gemini_model or "").strip() or cfg["model"]
    mode = diagnosis_result["effective_recommendation_mode"]
    schema_cls = _SCHEMA_BY_MODE[mode]

    # Check API key cleanly before attempting client creation (skip if injected mock client provided)
    if client is None and not api_key:
        return _build_deterministic_envelope(
            sample_with_pred,
            prediction_source,
            diagnosis_result,
            shap_explanation,
            retrieved_kb,
            violation_table_rows,
            resolved_model,
            status="recommendation_unavailable",
            error_info={
                "code": "missing_api_key",
                "message": "GEMINI_API_KEY is not configured locally in .env.",
            },
        )

    gemini_context = build_gemini_input_context(
        sample_with_pred, diagnosis_result, shap_explanation, retrieved_kb
    )
    system_instruction, user_prompt = build_system_and_user_prompts(gemini_context)

    try:
        active_client = client if client is not None else get_gemini_client(
            api_key, timeout_seconds=timeout_seconds
        )
    except Exception as exc:
        err_code, _, safe_msg = _classify_api_error(exc, api_key)
        return _build_deterministic_envelope(
            sample_with_pred,
            prediction_source,
            diagnosis_result,
            shap_explanation,
            retrieved_kb,
            violation_table_rows,
            resolved_model,
            status="recommendation_unavailable",
            error_info={"code": err_code, "message": safe_msg},
        )

    gen_config = genai_types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=GEMINI_GENERATION_SETTINGS["temperature"],
        max_output_tokens=GEMINI_GENERATION_SETTINGS["max_output_tokens"],
        thinking_config=genai_types.ThinkingConfig(
            thinking_level=genai_types.ThinkingLevel.LOW
        ),
        response_mime_type=GEMINI_GENERATION_SETTINGS["response_mime_type"],
        response_json_schema=build_gemini_json_schema(schema_cls),
    )

    raw_response = None
    last_error = None
    api_attempts = 0
    api_start = time.perf_counter()
    for attempt in range(1, MAX_TRANSIENT_ATTEMPTS + 1):
        api_attempts = attempt
        try:
            raw_response = active_client.models.generate_content(
                model=resolved_model,
                contents=user_prompt,
                config=gen_config,
            )
            last_error = None
            break
        except Exception as exc:
            err_code, retryable, safe_msg = _classify_api_error(exc, api_key)
            last_error = {"code": err_code, "message": safe_msg, "attempts": attempt}
            if not retryable or attempt >= MAX_TRANSIENT_ATTEMPTS:
                break
    api_latency_ms = round((time.perf_counter() - api_start) * 1000.0, 2)

    if last_error is not None:
        return _build_deterministic_envelope(
            sample_with_pred,
            prediction_source,
            diagnosis_result,
            shap_explanation,
            retrieved_kb,
            violation_table_rows,
            resolved_model,
            status="recommendation_unavailable",
            error_info=last_error,
            api_attempts=api_attempts,
            api_latency_ms=api_latency_ms,
        )

    raw_llm_dict = None
    try:
        parsed_model = _check_response_safety_and_extract(raw_response, schema_cls)
        raw_llm_dict = parsed_model.model_dump()
        validated_dict = validate_gemini_recommendation(
            parsed_model, retrieved_kb, diagnosis_result
        )
    except ValueError as exc:
        detail = _scrub_secret(str(exc), api_key)
        if detail.startswith("empty_response:"):
            err_code = "empty_response"
        elif detail.startswith("safety_blocked:"):
            err_code = "safety_blocked_response"
        elif detail.startswith("malformed_json_or_schema:"):
            err_code = "invalid_json_or_schema"
        else:
            err_code = "unsupported_recommendation_rejected"
        return _build_deterministic_envelope(
            sample_with_pred,
            prediction_source,
            diagnosis_result,
            shap_explanation,
            retrieved_kb,
            violation_table_rows,
            resolved_model,
            status="recommendation_unavailable",
            raw_llm_response=raw_llm_dict,
            error_info={"code": err_code, "message": detail},
            api_attempts=api_attempts,
            api_latency_ms=api_latency_ms,
        )

    usage = None
    u_meta = getattr(raw_response, "usage_metadata", None)
    if u_meta is not None:
        usage = {
            "prompt_token_count": getattr(u_meta, "prompt_token_count", None),
            "candidates_token_count": getattr(u_meta, "candidates_token_count", None),
            "thoughts_token_count": getattr(u_meta, "thoughts_token_count", None),
            "total_token_count": getattr(u_meta, "total_token_count", None),
        }

    return _build_deterministic_envelope(
        sample_with_pred,
        prediction_source,
        diagnosis_result,
        shap_explanation,
        retrieved_kb,
        violation_table_rows,
        resolved_model,
        status="generated",
        validated_recommendations=validated_dict,
        raw_llm_response=raw_llm_dict,
        usage_metadata=usage,
        api_attempts=api_attempts,
        api_latency_ms=api_latency_ms,
    )
