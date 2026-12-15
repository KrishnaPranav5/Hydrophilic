"""
Reusable ML model loader, feature validator, and batch predictor for Stage 9.

Loads the user-provided RandomForestClassifier PKL once per batch, prepares
validated 18-column Pandas DataFrames without extra scaling, and maps classes
using the centralized CLASS_LABELS configuration from backend.database.
"""

import hashlib
import math
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from backend.database import CLASS_LABELS, SAFE_LABEL, UNSAFE_LABEL

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "ml" / "models" / "water_quality_model.pkl"
EXPECTED_MODEL_SHA256 = "903cd3b1ffa54b6554c5149d0bc99a6b047a97f45d4c93e954dda82d9d8a4245"

# Exact feature names and order verified from water_quality_model.pkl.feature_names_in_.
EXPECTED_FEATURE_NAMES = (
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
    "Source_Ground",
    "Source_Lake",
)

# 15 continuous measurements + integer Color (0..4); DB Total_Dissolved_Solids -> feature 15.
NUMERIC_FEATURE_TO_DB_COLUMN = {
    "pH": "pH",
    "Iron": "Iron",
    "Nitrate": "Nitrate",
    "Chloride": "Chloride",
    "Lead": "Lead",
    "Zinc": "Zinc",
    "Color": "Color",
    "Turbidity": "Turbidity",
    "Fluoride": "Fluoride",
    "Copper": "Copper",
    "Odor": "Odor",
    "Sulfate": "Sulfate",
    "Conductivity": "Conductivity",
    "Chlorine": "Chlorine",
    "Manganese": "Manganese",
    "Total Dissolved Solids": "Total_Dissolved_Solids",
}

VALID_COLOR_VALUES = frozenset({0, 1, 2, 3, 4})
SOURCE_ENCODING = {
    "Ground": (1, 0),
    "Lake": (0, 1),
}


def resolve_model_path(model_path=None):
    """Resolve and verify that the trained model file exists inside the project."""
    target = DEFAULT_MODEL_PATH if model_path is None else Path(model_path)
    if not target.is_absolute():
        target = BASE_DIR / target
    resolved = target.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Trained model file not found: {resolved}")
    return resolved


def compute_file_sha256(file_path):
    """Return lowercase hexadecimal SHA-256 checksum of file_path."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model_metadata(model):
    """Validate loaded estimator type, feature count/order, class labels, and methods."""
    if not isinstance(model, RandomForestClassifier):
        raise TypeError(
            f"Expected RandomForestClassifier, received {type(model).__module__}.{type(model).__name__}"
        )

    n_estimators = getattr(model, "n_estimators", None)
    if n_estimators != 100:
        raise ValueError(f"Expected n_estimators == 100, got {n_estimators}")

    n_features = getattr(model, "n_features_in_", None)
    if n_features != len(EXPECTED_FEATURE_NAMES):
        raise ValueError(
            f"Expected n_features_in_ == {len(EXPECTED_FEATURE_NAMES)}, got {n_features}"
        )

    raw_features = list(getattr(model, "feature_names_in_", []))
    if raw_features != list(EXPECTED_FEATURE_NAMES):
        raise ValueError(
            f"Model feature_names_in_ mismatch: expected {list(EXPECTED_FEATURE_NAMES)}, got {raw_features}"
        )

    if not callable(getattr(model, "predict", None)) or not callable(
        getattr(model, "predict_proba", None)
    ):
        raise TypeError("Loaded model must support both predict() and predict_proba().")

    classes_raw = list(getattr(model, "classes_", []))
    classes = [int(c) for c in classes_raw]
    if classes != [SAFE_LABEL, UNSAFE_LABEL]:
        raise ValueError(
            f"Unexpected classes_ ordering: expected {[SAFE_LABEL, UNSAFE_LABEL]}, got {classes}"
        )

    return {
        "algorithm": "RandomForestClassifier",
        "model_class": f"{type(model).__module__}.{type(model).__name__}",
        "n_estimators": int(n_estimators),
        "n_features_in": int(n_features),
        "feature_names": tuple(raw_features),
        "classes": classes,
        "safe_proba_index": classes.index(SAFE_LABEL),
        "unsafe_proba_index": classes.index(UNSAFE_LABEL),
        "supports_predict": True,
        "supports_predict_proba": True,
    }


def load_water_quality_model(model_path=None, expected_sha256=EXPECTED_MODEL_SHA256):
    """Load water_quality_model.pkl via joblib, verify checksum/metadata, and capture warnings."""
    resolved_path = resolve_model_path(model_path)
    actual_sha256 = compute_file_sha256(resolved_path)

    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ValueError(
            f"Model SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}"
        )

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        model = joblib.load(resolved_path)

    warning_messages = [
        f"{w.category.__name__}: {w.message}" for w in caught_warnings
    ]
    for w in caught_warnings:
        warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)

    metadata = verify_model_metadata(model)
    return {
        "model": model,
        "model_path": resolved_path,
        "sha256": actual_sha256,
        "warnings": warning_messages,
        **metadata,
    }


def validate_numeric_value(feature_name, value, allow_bool=False):
    """Validate that a single input measurement is present, numeric, and finite."""
    if value is None or (not allow_bool and isinstance(value, (bool, np.bool_))):
        raise ValueError(f"Invalid missing/boolean value for feature '{feature_name}': {value!r}")
    if isinstance(value, str) and not value.strip():
        raise ValueError(f"Empty string value for feature '{feature_name}'")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Non-numeric value for feature '{feature_name}': {value!r}"
        ) from error
    if not math.isfinite(numeric):
        raise ValueError(
            f"Non-finite value (NaN/Inf) for feature '{feature_name}': {value!r}"
        )
    return numeric


def validate_color_value(value):
    """Validate that Color matches the verified 0-4 integer category encoding."""
    numeric = validate_numeric_value("Color", value)
    if not numeric.is_integer():
        raise ValueError(f"Color must be an integer in 0..4, got {value!r}")
    int_val = int(numeric)
    if int_val not in VALID_COLOR_VALUES:
        raise ValueError(f"Color out of valid 0..4 range: got {int_val}")
    return int_val


def encode_source_value(source_value):
    """Encode verified categorical Source ('Ground' or 'Lake') into one-hot integers."""
    if not isinstance(source_value, str) or source_value not in SOURCE_ENCODING:
        raise ValueError(
            f"Unsupported or missing Source category {source_value!r}; expected 'Ground' or 'Lake'."
        )
    return SOURCE_ENCODING[source_value]


def prepare_features_dataframe(records):
    """Convert raw sample dict records into a strictly validated 18-column Pandas DataFrame."""
    if records is None:
        raise ValueError("Input records cannot be None.")
    record_list = list(records)
    if not record_list:
        raise ValueError("Input records sequence cannot be empty.")

    rows = []
    for idx, record in enumerate(record_list):
        if not isinstance(record, dict):
            raise TypeError(f"Sample at index {idx} must be a dict, got {type(record).__name__}")

        prepared_row = {}
        for feat_name, db_col in NUMERIC_FEATURE_TO_DB_COLUMN.items():
            # Allow caller dict to use either DB column name (Total_Dissolved_Solids)
            # or model feature name if Total_Dissolved_Solids is not present.
            if db_col in record:
                raw_val = record[db_col]
            elif feat_name in record:
                raw_val = record[feat_name]
            else:
                raise ValueError(
                    f"Missing required feature '{db_col}' (model input '{feat_name}') in record index {idx}."
                )

            if feat_name == "Color":
                prepared_row[feat_name] = validate_color_value(raw_val)
            else:
                prepared_row[feat_name] = validate_numeric_value(feat_name, raw_val)

        if "Source" not in record:
            raise ValueError(f"Missing required 'Source' field in record index {idx}.")
        source_ground, source_lake = encode_source_value(record["Source"])
        prepared_row["Source_Ground"] = source_ground
        prepared_row["Source_Lake"] = source_lake
        rows.append(prepared_row)

    df = pd.DataFrame(rows, columns=list(EXPECTED_FEATURE_NAMES))
    return validate_features_dataframe(df)


def validate_features_dataframe(df):
    """Validate Pandas DataFrame columns, exact feature order, finiteness, and encodings."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pandas.DataFrame, got {type(df).__name__}")
    if df.empty:
        raise ValueError("Input feature DataFrame cannot be empty.")

    actual_cols = list(df.columns)
    expected_cols = list(EXPECTED_FEATURE_NAMES)
    if set(actual_cols) != set(expected_cols):
        missing = [c for c in expected_cols if c not in actual_cols]
        extra = [c for c in actual_cols if c not in expected_cols]
        raise ValueError(
            f"Feature column mismatch. Missing={missing}, Unexpected={extra}"
        )
    if actual_cols != expected_cols:
        raise ValueError(
            f"Incorrect feature column order. Expected {expected_cols}, got {actual_cols}"
        )

    for idx in range(len(df)):
        row = df.iloc[idx]
        for feat_name in expected_cols:
            val = row[feat_name]
            if feat_name == "Color":
                validate_color_value(val)
            elif feat_name in ("Source_Ground", "Source_Lake"):
                numeric = validate_numeric_value(feat_name, val, allow_bool=True)
                if numeric not in (0.0, 1.0):
                    raise ValueError(
                        f"Encoded {feat_name} must be 0 or 1, got {val!r}"
                    )
            else:
                validate_numeric_value(feat_name, val)

        sg = int(row["Source_Ground"])
        sl = int(row["Source_Lake"])
        if (sg, sl) not in ((1, 0), (0, 1)):
            raise ValueError(
                f"Invalid one-hot Source encoding at row {idx}: Source_Ground={sg}, Source_Lake={sl}"
            )

    return df


def validate_prediction_outputs(
    pred_classes, pred_probas, expected_count, classes, safe_idx, unsafe_idx
):
    """Verify prediction shapes, labels, finite bounds, and Safe+Unsafe probability sums."""
    if len(pred_classes) != expected_count:
        raise ValueError(
            f"Prediction count mismatch: expected {expected_count}, got {len(pred_classes)}"
        )

    probas = np.asarray(pred_probas, dtype=float)
    if probas.ndim != 2 or probas.shape != (expected_count, len(classes)):
        raise ValueError(
            f"Probability matrix shape mismatch: expected {(expected_count, len(classes))}, got {probas.shape}"
        )

    if not np.all(np.isfinite(probas)):
        raise ValueError("Model returned non-finite (NaN/Inf) probability values.")
    if np.any(probas < 0.0) or np.any(probas > 1.0):
        raise ValueError("Model returned probability values outside [0.0, 1.0].")

    valid_labels = {SAFE_LABEL, UNSAFE_LABEL}
    results = []
    for idx in range(expected_count):
        label_int = int(pred_classes[idx])
        if label_int not in valid_labels:
            raise ValueError(f"Unexpected predicted class label {label_int!r} at index {idx}")

        prob_safe = float(probas[idx, safe_idx])
        prob_unsafe = float(probas[idx, unsafe_idx])
        if not math.isclose(prob_safe + prob_unsafe, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(
                f"Safe + Unsafe probabilities do not sum to 1.0 at index {idx}: {prob_safe} + {prob_unsafe}"
            )

        results.append({
            "predicted_target": label_int,
            "predicted_label": CLASS_LABELS[label_int],
            "probability_safe": prob_safe,
            "probability_unsafe": prob_unsafe,
        })

    return results


def predict_from_dataframe(model_bundle, features_df):
    """Run batch predict() and predict_proba() on an already-constructed DataFrame."""
    validated_df = validate_features_dataframe(features_df)
    model = model_bundle["model"]
    pred_classes = model.predict(validated_df)
    pred_probas = model.predict_proba(validated_df)

    return validate_prediction_outputs(
        pred_classes=pred_classes,
        pred_probas=pred_probas,
        expected_count=len(validated_df),
        classes=model_bundle["classes"],
        safe_idx=model_bundle["safe_proba_index"],
        unsafe_idx=model_bundle["unsafe_proba_index"],
    )


def predict_water_quality_batch(model_bundle, records):
    """Validate sample records, build 18-column DataFrame, and generate batch predictions."""
    record_list = list(records)
    features_df = prepare_features_dataframe(record_list)
    predictions = predict_from_dataframe(model_bundle, features_df)

    for rec, pred in zip(record_list, predictions):
        if "Sample_ID" in rec:
            pred["Sample_ID"] = int(rec["Sample_ID"])

    return predictions, features_df
