"""
Stage 2 internal water quality diagnosis engine (no SHAP or Gemini calls yet).

Evaluates a single recorded sample against BIS IS 10500:2012 (incl. Amd. 1 & 2),
WHO GDWQ 4th Edition (incl. 1st & 2nd Addenda), CPCB Class E / IS:2296, and
IS 456:2000 Clause 5.4 while tracking verified vs. assumed vs. excluded units.
"""

import hashlib
import json
import math
from pathlib import Path

from backend.database import (
    MODERATE_THRESHOLD,
    SAFE_THRESHOLD,
    is_valid_probability,
)

BASE_DIR = Path(__file__).resolve().parent.parent
STANDARDS_PATH = BASE_DIR / "data" / "knowledge_base" / "water_quality_standards.json"

SUPPORTED_INTENDED_USES = (
    "drinking_water",
    "irrigation_cooling",
    "construction",
    "industrial_process",
)


def load_standards_with_fingerprint(standards_path=STANDARDS_PATH):
    """Read standards JSON once from disk and return (config_dict, sha256_hex, resolved_path)."""
    resolved = Path(standards_path).resolve()
    raw_bytes = resolved.read_bytes()
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    config = json.loads(raw_bytes.decode("utf-8"))
    return config, sha256_hex, resolved


def load_standards_config(standards_path=STANDARDS_PATH):
    """Load verified and assumed standards definitions from JSON."""
    config, _, _ = load_standards_with_fingerprint(standards_path)
    return config


def assign_ml_category(probability_safe):
    """Assign Safe / Moderate / Critical using exact unrounded threshold comparisons."""
    if not is_valid_probability(probability_safe):
        raise ValueError(
            f"Invalid or missing Probability_Safe for diagnosis: {probability_safe!r}"
        )
    prob = float(probability_safe)
    if prob >= SAFE_THRESHOLD:
        return "Safe"
    if prob >= MODERATE_THRESHOLD:
        return "Moderate"
    return "Critical"


def _compute_magnitude(value, limit_val, direction):
    """Compute non-negative exceedance/deficit and percentage when limit_val > 0."""
    diff = (value - limit_val) if direction == "above" else (limit_val - value)
    pct = (diff / limit_val) * 100.0 if limit_val > 0 else None
    return {
        "absolute": round(diff, 6),
        "percent": round(pct, 2) if pct is not None else None,
    }


def _extract_finite_measurement(sample, db_col):
    """Return float measurement if valid and finite, else None."""
    raw = sample.get(db_col)
    if raw is None or isinstance(raw, bool):
        return None
    try:
        numeric = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return numeric


def _evaluate_bis_drinking(sample, unit_meta, bis_params):
    """Evaluate sample strictly against BIS IS 10500:2012 Acceptable/Permissible rules."""
    findings = []
    for param_name, spec in bis_params.items():
        u_info = unit_meta[param_name]
        if not u_info["assessable"]:
            continue
        val = _extract_finite_measurement(sample, u_info["db_column"])
        if val is None:
            continue

        min_acc = spec.get("min_acceptable")
        max_acc = spec.get("max_acceptable")
        max_perm = spec.get("max_permissible")
        tier = spec.get("health_severity_tier")
        unit_status = u_info["unit_status"]

        violation_status = None
        limit_checked = None
        direction = None
        is_serious_level = False

        if min_acc is not None and val < min_acc:
            violation_status = (
                "below_no_relaxation_limit"
                if max_perm is None
                else "below_acceptable_limit"
            )
            limit_checked = min_acc
            direction = "below"
        elif max_perm is not None and val > max_perm:
            violation_status = "exceeds_permissible_limit"
            limit_checked = max_perm
            direction = "above"
            if tier in ("serious_if_above_permissible", "serious_toxic_or_health"):
                is_serious_level = True
        elif max_acc is not None and val > max_acc:
            violation_status = (
                "exceeds_acceptable_within_permissible"
                if max_perm is not None
                else "exceeds_no_relaxation_limit"
            )
            limit_checked = max_acc
            direction = "above"
            if tier == "serious_toxic_or_health":
                is_serious_level = True

        if violation_status is not None:
            mag = _compute_magnitude(val, limit_checked, direction)
            if is_serious_level:
                severity_class = (
                    "verified_serious" if unit_status == "verified" else "potential_serious"
                )
            elif unit_status == "verified":
                severity_class = "verified_compliance"
            else:
                severity_class = spec.get("basis", "advisory")
            findings.append({
                "standard": "BIS_IS_10500_2012",
                "finding_type": "compliance_violation",
                "is_compliance_violation": True,
                "parameter": param_name,
                "recorded_value": val,
                "unit": u_info["unit"],
                "unit_status": unit_status,
                "assessment_nature": (
                    "verified_comparison"
                    if unit_status == "verified"
                    else "provisional_assumed_unit_comparison"
                ),
                "status": violation_status,
                "basis": spec["basis"],
                "severity": severity_class,
                "acceptable_range": {"min": min_acc, "max": max_acc},
                "permissible_max": max_perm,
                "compared_limit": limit_checked,
                "magnitude": mag,
                "reference": spec["reference"],
                "notes": spec["notes"],
            })

    return findings


def _evaluate_who_drinking(sample, unit_meta, who_params):
    """Evaluate sample strictly against WHO GDWQ 4th Ed. health-based & operational limits."""
    findings = []
    for param_name, spec in who_params.items():
        u_info = unit_meta[param_name]
        if not u_info["assessable"]:
            continue
        val = _extract_finite_measurement(sample, u_info["db_column"])
        if val is None:
            continue

        unit_status = u_info["unit_status"]
        gv = spec.get("guideline_value")

        if gv is not None and val > gv:
            is_health = spec["basis"] == "health_based"
            mag = _compute_magnitude(val, gv, "above")
            findings.append({
                "standard": "WHO_GDWQ_4TH_ED",
                "finding_type": "compliance_violation" if is_health else "operational_threshold",
                "is_compliance_violation": True,
                "parameter": param_name,
                "recorded_value": val,
                "unit": u_info["unit"],
                "unit_status": unit_status,
                "assessment_nature": (
                    "verified_comparison"
                    if unit_status == "verified"
                    else "provisional_assumed_unit_comparison"
                ),
                "status": "exceeds_who_guideline",
                "basis": spec["basis"],
                "is_provisional_guideline": bool(spec.get("is_provisional", False)),
                "severity": (
                    "verified_serious"
                    if (is_health and unit_status == "verified")
                    else ("potential_serious" if is_health else "operational_advisory")
                ),
                "compared_limit": gv,
                "magnitude": mag,
                "reference": spec["reference"],
            })
        elif param_name == "pH":
            min_op = spec["min_operational"]
            max_op = spec["max_operational"]
            if val < min_op or val > max_op:
                limit = min_op if val < min_op else max_op
                direction = "below" if val < min_op else "above"
                findings.append({
                    "standard": "WHO_GDWQ_4TH_ED",
                    "finding_type": "conditional_operational_guidance",
                    "is_compliance_violation": False,
                    "conditional_context": "free_chlorine_disinfection_efficacy",
                    "parameter": param_name,
                    "recorded_value": val,
                    "unit": u_info["unit"],
                    "unit_status": unit_status,
                    "assessment_nature": "conditional_operational_guidance",
                    "status": "outside_who_operational_range",
                    "basis": "operational",
                    "is_provisional_guideline": False,
                    "severity": "operational_advisory",
                    "compared_limit": limit,
                    "magnitude": _compute_magnitude(val, limit, direction),
                    "reference": spec["reference"],
                    "notes": "Conditional operational guidance for free-chlorine disinfection only; NOT an independent drinking-water compliance violation when pH is within BIS IS 10500 (6.5-8.5).",
                })

    return findings


def _evaluate_non_potable_profiles(sample, unit_meta, profiles):
    """Evaluate CPCB Class E (Irrigation/Cooling) and IS 456:2000 (Construction) limits."""
    results = {}

    # 1. CPCB Class E / IS:2296
    class_e = profiles["irrigation_cooling_cpcb_class_e"]
    class_e_violations = []
    for param_name, rule in class_e["parameters"].items():
        u_info = unit_meta[param_name]
        val = _extract_finite_measurement(sample, u_info["db_column"])
        if val is None:
            continue
        if rule.get("min") is not None and val < rule["min"]:
            class_e_violations.append({
                "parameter": param_name,
                "recorded_value": val,
                "unit": u_info["unit"],
                "unit_status": u_info["unit_status"],
                "limit": rule["min"],
                "direction": "below",
                "magnitude": _compute_magnitude(val, rule["min"], "below"),
            })
        elif rule.get("max") is not None and val > rule["max"]:
            class_e_violations.append({
                "parameter": param_name,
                "recorded_value": val,
                "unit": u_info["unit"],
                "unit_status": u_info["unit_status"],
                "limit": rule["max"],
                "direction": "above",
                "magnitude": _compute_magnitude(val, rule["max"], "above"),
            })
    results["irrigation_cooling"] = {
        "reference": class_e["reference"],
        "violations": class_e_violations,
        "within_assessed_limits": len(class_e_violations) == 0,
        "required_lab_verification": class_e["required_missing_lab_tests"],
    }

    # 2. IS 456:2000 Construction (Concrete Mixing / Curing)
    is456 = profiles["construction_is456_2000"]
    is456_violations = []
    for rule_key, rule in is456["parameters"].items():
        param_name = rule.get("db_parameter", rule_key)
        u_info = unit_meta[param_name]
        val = _extract_finite_measurement(sample, u_info["db_column"])
        if val is None:
            continue
        if rule.get("min") is not None and val < rule["min"]:
            is456_violations.append({
                "rule": rule_key,
                "parameter": param_name,
                "recorded_value": val,
                "unit": u_info["unit"],
                "unit_status": u_info["unit_status"],
                "limit": rule["min"],
                "direction": "below",
                "magnitude": _compute_magnitude(val, rule["min"], "below"),
            })
        elif rule.get("max") is not None and val > rule["max"]:
            is456_violations.append({
                "rule": rule_key,
                "parameter": param_name,
                "recorded_value": val,
                "unit": u_info["unit"],
                "unit_status": u_info["unit_status"],
                "limit": rule["max"],
                "direction": "above",
                "magnitude": _compute_magnitude(val, rule["max"], "above"),
            })
    results["construction"] = {
        "reference": is456["reference"],
        "violations": is456_violations,
        "within_assessed_rcc_limits": len(is456_violations) == 0,
        "within_assessed_pcc_limits": not any(
            v["rule"] != "Chloride_RCC" for v in is456_violations
        ),
        "required_lab_verification": is456["required_missing_lab_tests"],
    }

    return results


def _collect_unassessed_parameters(sample, unit_meta):
    """List parameters excluded from standards comparisons and missing values."""
    unassessed = []
    for param_name, u_info in unit_meta.items():
        raw_val = sample.get(u_info["db_column"])
        if not u_info["assessable"]:
            unassessed.append({
                "parameter": param_name,
                "db_column": u_info["db_column"],
                "recorded_value": raw_val,
                "unit_status": u_info["unit_status"],
                "reason": u_info["notes"],
            })
        elif _extract_finite_measurement(sample, u_info["db_column"]) is None:
            unassessed.append({
                "parameter": param_name,
                "db_column": u_info["db_column"],
                "recorded_value": raw_val,
                "unit_status": u_info["unit_status"],
                "reason": "Missing or non-finite measurement value in recorded sample.",
            })
    return unassessed


def diagnose_water_sample(sample, intended_use="drinking_water", standards_config=None):
    """Run internal diagnosis on one water sample without altering Target or Probability_Safe."""
    if not isinstance(sample, dict):
        raise TypeError("Sample record must be a dictionary.")
    if intended_use not in SUPPORTED_INTENDED_USES:
        raise ValueError(
            f"Unsupported intended_use {intended_use!r}; expected one of {SUPPORTED_INTENDED_USES}"
        )

    config = standards_config or load_standards_config()
    unit_meta = config["unit_assumptions"]

    prob_safe = sample.get("Probability_Safe")
    ml_category = assign_ml_category(prob_safe)
    prob_safe_float = float(prob_safe)
    prob_unsafe_float = 1.0 - prob_safe_float

    bis_findings = _evaluate_bis_drinking(
        sample, unit_meta, config["drinking_standards"]["bis_is10500"]["parameters"]
    )
    who_findings = _evaluate_who_drinking(
        sample, unit_meta, config["drinking_standards"]["who_gdwq_4th_ed"]["parameters"]
    )
    non_potable = _evaluate_non_potable_profiles(
        sample, unit_meta, config["intended_use_profiles"]
    )
    unassessed = _collect_unassessed_parameters(sample, unit_meta)

    all_drinking = [
        f for f in (bis_findings + who_findings) if f.get("is_compliance_violation", True)
    ]
    conditional_operational_guidance = [
        f for f in who_findings if not f.get("is_compliance_violation", True)
    ]
    verified_violation = any(
        f["unit_status"] == "verified" and f["standard"] == "BIS_IS_10500_2012"
        for f in all_drinking
    )
    serious_violation = any(f["severity"] == "verified_serious" for f in all_drinking)
    potential_violation = any(
        f["unit_status"] == "assumed" for f in all_drinking
    ) or any(
        v["unit_status"] == "assumed"
        for profile in non_potable.values()
        for v in profile["violations"]
    )
    potential_serious_violation = any(f["severity"] == "potential_serious" for f in all_drinking)

    if ml_category == "Critical":
        effective_mode = "Alternative_Water_Utilization"
    elif ml_category == "Moderate":
        effective_mode = "Targeted_Corrective_Treatment"
    elif verified_violation or serious_violation or potential_serious_violation:
        effective_mode = "Corrective_Assessment_And_Verification_Override"
    else:
        effective_mode = "Final_Drinking_Preparation_And_Verification"

    profiles_cfg = config["intended_use_profiles"]
    if intended_use == "drinking_water":
        required_lab = list(profiles_cfg["drinking_water_missing_lab_tests"])
    elif intended_use == "irrigation_cooling":
        required_lab = list(profiles_cfg["irrigation_cooling_cpcb_class_e"]["required_missing_lab_tests"])
    elif intended_use == "construction":
        required_lab = list(profiles_cfg["construction_is456_2000"]["required_missing_lab_tests"])
    else:
        required_lab = list(profiles_cfg["industrial_process_missing_lab_tests"])

    limitations = [
        "All chemical, turbidity, and conductivity limits use assumed academic demonstration units (only pH is independently verified as dimensionless).",
        "Color (0-4 categorical scale), Odor (unverified unit), and Chlorine (unverified form/treatment context) are excluded from numeric compliance checks.",
        "Dataset lacks microbiological (Coliform/E. coli), BOD/DO, SAR/Boron, and organic/suspended solids data; 16 parameters alone cannot certify potable or non-potable suitability.",
    ]

    return {
        "standards_version": config["standards_version"],
        "sample_id": sample.get("Sample_ID"),
        "source": sample.get("Source"),
        "intended_use": intended_use,
        "stored_target": sample.get("Target"),
        "probability_safe": prob_safe_float,
        "probability_unsafe": prob_unsafe_float,
        "ml_category": ml_category,
        "effective_recommendation_mode": effective_mode,
        "verified_violation": verified_violation,
        "serious_violation": serious_violation,
        "potential_violation": potential_violation,
        "potential_serious_violation": potential_serious_violation,
        "bis_drinking_findings": bis_findings,
        "who_drinking_findings": who_findings,
        "conditional_operational_guidance": conditional_operational_guidance,
        "non_potable_assessments": non_potable,
        "unassessed_parameters": unassessed,
        "required_lab_verification": required_lab,
        "assessment_limitations": limitations,
    }


def combine_diagnosis_and_shap(diagnosis_result, shap_explanation):
    """Combine independent standards diagnosis and internal TreeSHAP output for Stage 5 RAG."""
    if not isinstance(diagnosis_result, dict) or not isinstance(shap_explanation, dict):
        raise TypeError("Both diagnosis_result and shap_explanation must be dicts.")

    diag_id = diagnosis_result.get("sample_id")
    shap_id = shap_explanation.get("sample_id")
    if diag_id is not None and shap_id is not None and int(diag_id) != int(shap_id):
        raise ValueError(
            f"Sample_ID mismatch between diagnosis ({diag_id}) and SHAP ({shap_id})."
        )

    return {
        "sample_id": diag_id if diag_id is not None else shap_id,
        "ml_category": diagnosis_result["ml_category"],
        "effective_recommendation_mode": diagnosis_result["effective_recommendation_mode"],
        "verified_violation": diagnosis_result["verified_violation"],
        "serious_violation": diagnosis_result["serious_violation"],
        "potential_violation": diagnosis_result["potential_violation"],
        "potential_serious_violation": diagnosis_result["potential_serious_violation"],
        "standards_analysis": diagnosis_result,
        "shap_explanation": shap_explanation,
        "integration_guardrails": [
            "Standards analysis governs compliance findings and override flags; SHAP never overrides verified or potential standards violations.",
            "SHAP contributions reflect Random Forest probability shifts and do not establish physical contamination causes.",
            "Source_Ground and Source_Lake must never be treated as chemical contaminants or treatment targets.",
            "Color, Odor, and Chlorine remain excluded from numerical regulatory comparisons even when influential in SHAP.",
        ],
    }
