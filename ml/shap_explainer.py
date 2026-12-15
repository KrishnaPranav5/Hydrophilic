"""
Stage 3 internal SHAP explainability module for the RandomForestClassifier.

Uses shap.TreeExplainer with feature_perturbation="tree_path_dependent" to
compute exact tree-path Shapley contributions toward/against the Unsafe (1)
probability in raw probability space. Output is strictly internal/JSON-ready.
"""

import hashlib
import math
import threading
import time

import numpy as np
import shap

from backend.database import UNSAFE_LABEL, RuntimeResourceMismatchError, is_valid_probability
from ml.diagnosis_engine import STANDARDS_PATH, load_standards_with_fingerprint
from ml.model_loader import (
    EXPECTED_FEATURE_NAMES,
    predict_from_dataframe,
    prepare_features_dataframe,
)
from ml.prediction_service import (
    get_cached_model_bundle,
    verify_loaded_model_consistency,
)

SHAP_CONFIG_VERSION = "2026-12-stage3-tree-path-v1"
ADDITIVITY_TOLERANCE = 1e-6
SOURCE_FEATURES = frozenset({"Source_Ground", "Source_Lake"})

_EXPLAINER_LOCK = threading.Lock()
_TREE_EXPLAINER = None
_EXPLAINER_MODEL_ID = None
_EXPLAINER_MODEL_SHA256 = None
_EXPLAINER_INIT_TIME_MS = None


def _build_feature_metadata_lookup():
    """Map all 18 trained features to explicit interpretation and standards metadata."""
    standards_cfg, std_sha256, std_path = load_standards_with_fingerprint()
    unit_assumptions = standards_cfg["unit_assumptions"]
    lookup = {}
    for feat in EXPECTED_FEATURE_NAMES:
        if feat in SOURCE_FEATURES:
            lookup[feat] = {
                "is_source_indicator": True,
                "is_chemical_measurement": False,
                "standards_unit_status": "categorical_source_indicator",
                "regulatory_eligible": False,
                "interpretation_note": (
                    "Source category indicator only; never a chemical contaminant or treatment target."
                ),
            }
        else:
            u_info = unit_assumptions[feat]
            unit_status = u_info["unit_status"]
            lookup[feat] = {
                "is_source_indicator": False,
                "is_chemical_measurement": feat not in ("pH", "Turbidity", "Conductivity", "Color", "Odor"),
                "standards_unit_status": unit_status,
                "regulatory_eligible": bool(u_info["assessable"]),
                "unit": u_info["unit"],
                "interpretation_note": (
                    "Excluded from regulatory comparisons; SHAP contribution reflects ML model pattern only."
                    if not u_info["assessable"]
                    else "Influences ML probability; treatment requires verified/provisional standards findings."
                ),
            }
    return lookup, std_sha256, std_path


_FEATURE_METADATA, _FEATURE_METADATA_STANDARDS_SHA256, _FEATURE_METADATA_STANDARDS_PATH = _build_feature_metadata_lookup()


def verify_shap_standards_consistency():
    """Fail closed if standards JSON on disk changed after SHAP feature metadata was built."""
    disk_sha = hashlib.sha256(_FEATURE_METADATA_STANDARDS_PATH.read_bytes()).hexdigest()
    if disk_sha != _FEATURE_METADATA_STANDARDS_SHA256:
        raise RuntimeResourceMismatchError(
            "Standards configuration changed after SHAP feature metadata was initialized; restart required."
        )


def verify_shap_explainer_model_association(expected_model_sha256=None):
    """Fail closed if a cached TreeExplainer is bound to a different model SHA-256."""
    if (
        _TREE_EXPLAINER is not None
        and expected_model_sha256 is not None
        and _EXPLAINER_MODEL_SHA256 is not None
        and _EXPLAINER_MODEL_SHA256 != expected_model_sha256
    ):
        raise RuntimeResourceMismatchError(
            "Cached SHAP TreeExplainer is associated with an older model SHA-256; restart or reset required."
        )


def get_cached_tree_explainer(model, model_sha256=None):
    """Lazily create and reuse a thread-safe shap.TreeExplainer bound to model & SHA-256."""
    global _TREE_EXPLAINER, _EXPLAINER_MODEL_ID, _EXPLAINER_MODEL_SHA256, _EXPLAINER_INIT_TIME_MS
    model_id = id(model)
    if (
        _TREE_EXPLAINER is not None
        and _EXPLAINER_MODEL_ID == model_id
        and (model_sha256 is None or _EXPLAINER_MODEL_SHA256 == model_sha256)
    ):
        return _TREE_EXPLAINER, float(_EXPLAINER_INIT_TIME_MS), True

    with _EXPLAINER_LOCK:
        if (
            _TREE_EXPLAINER is not None
            and _EXPLAINER_MODEL_ID == model_id
            and (model_sha256 is None or _EXPLAINER_MODEL_SHA256 == model_sha256)
        ):
            return _TREE_EXPLAINER, float(_EXPLAINER_INIT_TIME_MS), True

        start = time.perf_counter()
        explainer = shap.TreeExplainer(
            model,
            feature_perturbation="tree_path_dependent",
            model_output="raw",
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        _TREE_EXPLAINER = explainer
        _EXPLAINER_MODEL_ID = model_id
        _EXPLAINER_MODEL_SHA256 = model_sha256
        _EXPLAINER_INIT_TIME_MS = elapsed_ms
        return _TREE_EXPLAINER, float(elapsed_ms), False


def reset_cached_tree_explainer():
    """Clear cached TreeExplainer instance cleanly for cold-start timing tests."""
    global _TREE_EXPLAINER, _EXPLAINER_MODEL_ID, _EXPLAINER_MODEL_SHA256, _EXPLAINER_INIT_TIME_MS
    with _EXPLAINER_LOCK:
        _TREE_EXPLAINER = None
        _EXPLAINER_MODEL_ID = None
        _EXPLAINER_MODEL_SHA256 = None
        _EXPLAINER_INIT_TIME_MS = None
        _EXPLAINER_INIT_TIME_MS = None


def _compare_with_stored_prediction(sample, pred_target, safe_prob):
    """Compare live model output against stored DB fields without mutating DB."""
    status = sample.get("Prediction_Status")
    stored_target = sample.get("Target")
    stored_prob = sample.get("Probability_Safe")

    if status != "Predicted" or stored_target is None or not is_valid_probability(stored_prob):
        return {
            "has_stored_prediction": False,
            "matches_target": None,
            "probability_safe_diff": None,
            "discrepancy_detected": False,
            "note": "No complete stored MySQL prediction on sample record.",
        }

    stored_target_int = int(stored_target)
    stored_prob_float = float(stored_prob)
    prob_diff = abs(stored_prob_float - float(safe_prob))
    matches_target = stored_target_int == int(pred_target)
    discrepancy = (not matches_target) or (prob_diff > ADDITIVITY_TOLERANCE)

    return {
        "has_stored_prediction": True,
        "stored_target": stored_target_int,
        "stored_probability_safe": stored_prob_float,
        "matches_target": matches_target,
        "probability_safe_diff": float(round(prob_diff, 12)),
        "discrepancy_detected": discrepancy,
        "note": (
            "Discrepancy between stored prediction and live model output (stored DB left unchanged)."
            if discrepancy
            else "Live model prediction matches stored MySQL prediction."
        ),
    }


def _extract_unsafe_shap_vector(raw_shap, expected_values, unsafe_idx, n_features, n_classes):
    """Validate TreeExplainer output shape and extract 1D Unsafe feature vector & baseline."""
    arr = np.asarray(raw_shap, dtype=float)
    if arr.ndim != 3 or arr.shape != (1, n_features, n_classes):
        raise RuntimeError(
            f"Unexpected SHAP output shape {arr.shape}; expected {(1, n_features, n_classes)}"
        )
    if not np.all(np.isfinite(arr)):
        raise RuntimeError("SHAP output contains non-finite (NaN/Inf) contributions.")

    exp_arr = np.asarray(expected_values, dtype=float)
    if exp_arr.ndim != 1 or exp_arr.shape[0] != n_classes:
        raise RuntimeError(
            f"Unexpected SHAP expected_value shape {exp_arr.shape}; expected ({n_classes},)"
        )
    baseline = float(exp_arr[unsafe_idx])
    if not math.isfinite(baseline):
        raise RuntimeError("SHAP baseline expected_value is non-finite.")

    return arr[0, :, unsafe_idx], baseline


def explain_water_sample(sample, model_bundle=None, top_k=5):
    """Compute JSON-serializable TreeSHAP explanation for the Unsafe (1) class on one sample."""
    if not isinstance(sample, dict):
        raise TypeError("Sample record must be a dictionary.")

    verify_shap_standards_consistency()
    bundle = model_bundle if model_bundle is not None else get_cached_model_bundle()
    verify_loaded_model_consistency(bundle)
    model = bundle["model"]
    model_sha256 = bundle.get("sha256")
    verify_shap_explainer_model_association(expected_model_sha256=model_sha256)
    classes = list(getattr(model, "classes_", []))
    if UNSAFE_LABEL not in classes:
        raise ValueError(f"UNSAFE_LABEL={UNSAFE_LABEL} not found in model.classes_={classes}")
    unsafe_idx = int(classes.index(UNSAFE_LABEL))

    # Reuse exact 18-feature Pandas DataFrame preparation and batch predictor.
    features_df = prepare_features_dataframe([sample])
    if list(features_df.columns) != list(EXPECTED_FEATURE_NAMES):
        raise RuntimeError("Prepared DataFrame columns do not match trained model feature order.")

    prediction = predict_from_dataframe(bundle, features_df)[0]
    safe_prob = float(prediction["probability_safe"])
    unsafe_prob = float(prediction["probability_unsafe"])

    explainer, init_time_ms, reused = get_cached_tree_explainer(model, model_sha256=model_sha256)
    with _EXPLAINER_LOCK:
        explain_start = time.perf_counter()
        raw_shap = explainer.shap_values(features_df)
        explain_time_ms = (time.perf_counter() - explain_start) * 1000.0

    unsafe_vector, baseline_val = _extract_unsafe_shap_vector(
        raw_shap=raw_shap,
        expected_values=explainer.expected_value,
        unsafe_idx=unsafe_idx,
        n_features=len(EXPECTED_FEATURE_NAMES),
        n_classes=len(classes),
    )

    contrib_sum = float(np.sum(unsafe_vector, dtype=float))
    baseline_plus_sum = float(baseline_val + contrib_sum)
    abs_diff = float(abs(baseline_plus_sum - unsafe_prob))
    additivity_passed = bool(
        math.isfinite(baseline_plus_sum) and abs_diff <= ADDITIVITY_TOLERANCE
    )
    if not additivity_passed:
        raise RuntimeError(
            f"SHAP additivity check failed: baseline+sum={baseline_plus_sum} vs "
            f"model_unsafe_prob={unsafe_prob} (diff={abs_diff} > tol={ADDITIVITY_TOLERANCE})"
        )

    contributions = []
    for idx, feat_name in enumerate(EXPECTED_FEATURE_NAMES):
        shap_val = float(unsafe_vector[idx])
        raw_input_val = features_df.iloc[0, idx]
        input_val = (
            int(raw_input_val)
            if feat_name in ("Color", "Source_Ground", "Source_Lake")
            else float(raw_input_val)
        )
        direction = (
            "towards_unsafe"
            if shap_val > 0.0
            else ("against_unsafe" if shap_val < 0.0 else "neutral")
        )
        contributions.append({
            "feature_index": int(idx),
            "feature": str(feat_name),
            "input_value": input_val,
            "shap_value": shap_val,
            "abs_shap_value": float(abs(shap_val)),
            "direction": direction,
            "metadata": dict(_FEATURE_METADATA[feat_name]),
        })

    ranked = sorted(contributions, key=lambda item: item["abs_shap_value"], reverse=True)
    towards_unsafe = sorted(
        [c for c in contributions if c["shap_value"] > 0.0],
        key=lambda item: item["shap_value"],
        reverse=True,
    )[:top_k]
    against_unsafe = sorted(
        [c for c in contributions if c["shap_value"] < 0.0],
        key=lambda item: item["shap_value"],
    )[:top_k]

    sample_id_raw = sample.get("Sample_ID")
    sample_id = None if sample_id_raw is None else int(sample_id_raw)
    stored_comparison = _compare_with_stored_prediction(
        sample=sample,
        pred_target=prediction["predicted_target"],
        safe_prob=safe_prob,
    )

    return {
        "sample_id": sample_id,
        "predicted_class": int(prediction["predicted_target"]),
        "predicted_label": str(prediction["predicted_label"]),
        "safe_probability": safe_prob,
        "unsafe_probability": unsafe_prob,
        "stored_prediction_comparison": stored_comparison,
        "explained_class": "Unsafe",
        "explained_class_label": int(UNSAFE_LABEL),
        "explained_class_index": int(unsafe_idx),
        "explanation_output_space": "probability",
        "feature_perturbation": str(explainer.feature_perturbation),
        "baseline_value": baseline_val,
        "feature_contributions": contributions,
        "ranked_feature_contributions": ranked,
        "top_contributors_towards_unsafe": towards_unsafe,
        "top_contributors_against_unsafe": against_unsafe,
        "additivity_check": {
            "passed": True,
            "tolerance": float(ADDITIVITY_TOLERANCE),
            "baseline_value": baseline_val,
            "contributions_sum": contrib_sum,
            "baseline_plus_sum": baseline_plus_sum,
            "model_unsafe_probability": unsafe_prob,
            "abs_diff": abs_diff,
        },
        "explainer_reused": bool(reused),
        "explainer_init_time_ms": float(round(init_time_ms, 3)),
        "explanation_time_ms": float(round(explain_time_ms, 3)),
        "internal_use_disclaimer": (
            "TreeSHAP explains learned Random Forest probability shifts under tree_path_dependent perturbation; "
            "it does not establish physical contamination causes or regulatory compliance."
        ),
    }
