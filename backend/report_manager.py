"""
Stage 8 report caching, SHA-256 data hashing, and PNG reuse manager.

Coordinates deterministic per-graph hashing, historical_reports lookups/upserts,
file validation, and per-graph synchronization for single-process FastAPI.
"""

from datetime import date, datetime
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import threading

from backend.database import (
    CLASS_MAPPING_VERIFIED,
    PARAMETER_DISPLAY_NAMES,
    SAFE_LABEL,
    classify_prediction_record,
    get_historical_report,
    is_complete_prediction_record,
    is_valid_probability,
    upsert_historical_report,
)
from backend.graphs import (
    BASE_DIR,
    GENERATED_REPORTS_DIR,
    generate_parameter_trend,
    generate_prediction_distribution,
    generate_probability_trend,
    generate_turbidity_trend,
    is_valid_number,
)
import matplotlib.image as mpimg

# Increment this constant whenever graph styling or rendering logic changes.
GRAPH_FORMAT_VERSION = "v1"

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

# Per-graph-identity locks ensure concurrent identical uncached requests wait cleanly
# without blocking unrelated graphs or deadlocking on PLOT_LOCK.
KEY_LOCKS_GUARD = threading.Lock()
KEY_LOCKS = {}


def get_identity_lock(identity_tuple):
    """Return a dedicated lock for one unique 5-part graph identity."""
    with KEY_LOCKS_GUARD:
        lock = KEY_LOCKS.get(identity_tuple)
        if lock is None:
            lock = threading.Lock()
            KEY_LOCKS[identity_tuple] = lock
        return lock


def to_iso_date(value):
    """Convert date/datetime/string to a stable YYYY-MM-DD string."""
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def normalize_numeric(value):
    """Normalize Decimal/float/int values deterministically, preserving precision."""
    if value is None:
        return None
    if isinstance(value, Decimal):
        value = float(value)
    if not is_valid_number(value):
        return None
    return float(value)


def normalize_probability(value):
    """Normalize Probability_Safe consistently (valid 0..1 float, else None)."""
    if not is_valid_probability(value):
        return None
    return float(value)


def sort_samples_deterministically(samples):
    """Return samples ordered consistently by Sample_Date ASC, Sample_ID ASC."""
    return sorted(
        samples,
        key=lambda row: (to_iso_date(row["Sample_Date"]), int(row["Sample_ID"])),
    )


def build_hash_payload(
    samples,
    district_id,
    water_body_name,
    source,
    graph_type,
    parameter_name="",
    class_mapping_verified=CLASS_MAPPING_VERIFIED,
    safe_label_value=SAFE_LABEL,
    format_version=GRAPH_FORMAT_VERSION,
):
    """Build the deterministic JSON-serializable payload containing only fields relevant to one graph."""
    sorted_samples = sort_samples_deterministically(samples)

    if graph_type == "probability_trend":
        records = [
            {
                "Sample_ID": int(row["Sample_ID"]),
                "Sample_Date": to_iso_date(row["Sample_Date"]),
                "Prediction_Status": row.get("Prediction_Status"),
                "Target": (
                    int(row["Target"]) if is_complete_prediction_record(row) else None
                ),
                "Probability_Safe": (
                    normalize_probability(row.get("Probability_Safe"))
                    if is_complete_prediction_record(row)
                    else None
                ),
            }
            for row in sorted_samples
        ]
        return {
            "format_version": format_version,
            "graph_type": "probability_trend",
            "district_id": int(district_id),
            "water_body_name": water_body_name,
            "source": source,
            "records": records,
        }

    if graph_type == "parameter_trend":
        if parameter_name not in PARAMETER_DISPLAY_NAMES:
            raise ValueError(f"Unsupported parameter: {parameter_name}")
        records = [
            {
                "Sample_ID": int(row["Sample_ID"]),
                "Sample_Date": to_iso_date(row["Sample_Date"]),
                "value": normalize_numeric(row.get(parameter_name)),
            }
            for row in sorted_samples
        ]
        return {
            "format_version": format_version,
            "graph_type": "parameter_trend",
            "parameter_name": parameter_name,
            "district_id": int(district_id),
            "water_body_name": water_body_name,
            "source": source,
            "records": records,
        }

    if graph_type == "prediction_distribution":
        records = []
        for row in sorted_samples:
            diag = classify_prediction_record(row)
            target_for_hash = (
                int(row["Target"])
                if diag["state"] in ("complete", "incomplete_target_only")
                else None
            )
            records.append({
                "Sample_ID": int(row["Sample_ID"]),
                "Prediction_Status": row.get("Prediction_Status"),
                "record_state": diag["state"],
                "Target": target_for_hash,
            })
        return {
            "format_version": format_version,
            "graph_type": "prediction_distribution",
            "district_id": int(district_id),
            "water_body_name": water_body_name,
            "source": source,
            "class_mapping_verified": bool(class_mapping_verified),
            "safe_label_value": safe_label_value,
            "records": records,
        }

    if graph_type == "turbidity_trend":
        records = [
            {
                "Sample_ID": int(row["Sample_ID"]),
                "Sample_Date": to_iso_date(row["Sample_Date"]),
                "Turbidity": normalize_numeric(row.get("Turbidity")),
            }
            for row in sorted_samples
        ]
        return {
            "format_version": format_version,
            "graph_type": "turbidity_trend",
            "district_id": int(district_id),
            "water_body_name": water_body_name,
            "source": source,
            "records": records,
        }

    raise ValueError(f"Unsupported graph_type: {graph_type}")


def compute_graph_data_hash(
    samples,
    district_id,
    water_body_name,
    source,
    graph_type,
    parameter_name="",
    class_mapping_verified=CLASS_MAPPING_VERIFIED,
    safe_label_value=SAFE_LABEL,
    format_version=GRAPH_FORMAT_VERSION,
):
    """Compute a 64-character SHA-256 hex digest from a graph's deterministic data payload."""
    payload = build_hash_payload(
        samples=samples,
        district_id=district_id,
        water_body_name=water_body_name,
        source=source,
        graph_type=graph_type,
        parameter_name=parameter_name,
        class_mapping_verified=class_mapping_verified,
        safe_label_value=safe_label_value,
        format_version=format_version,
    )
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def resolve_safe_report_path(image_path):
    """Resolve stored image_path strictly inside generated_reports/, or return None."""
    if not image_path or not isinstance(image_path, str):
        return None
    normalized = image_path.replace("\\", "/").lstrip("/")
    reports_root = GENERATED_REPORTS_DIR.resolve()
    candidate = (BASE_DIR / normalized).resolve()
    if candidate == reports_root or not candidate.is_relative_to(reports_root):
        return None
    return candidate


def is_valid_png_file(file_path):
    """Verify file_path exists, has a PNG signature, and decodes cleanly via Matplotlib."""
    if file_path is None or not file_path.is_file():
        return False
    try:
        if file_path.stat().st_size <= len(PNG_SIGNATURE):
            return False
        with open(file_path, "rb") as file:
            if file.read(len(PNG_SIGNATURE)) != PNG_SIGNATURE:
                return False
        image = mpimg.imread(file_path)
        if image is None or getattr(image, "ndim", 0) not in (2, 3):
            return False
        if image.shape[0] <= 0 or image.shape[1] <= 0:
            return False
        if image.ndim == 3 and image.shape[2] not in (3, 4):
            return False
        return True
    except Exception:
        return False


def build_versioned_image_url(image_path, safe_file_path):
    """Build a root-relative PNG URL with file mtime_ns for cache invalidation on rewrite."""
    normalized_url = "/" + image_path.replace("\\", "/").lstrip("/")
    return f"{normalized_url}?v={safe_file_path.stat().st_mtime_ns}"


def check_graph_availability(
    samples,
    graph_type,
    parameter_name="",
    class_mapping_verified=CLASS_MAPPING_VERIFIED,
    safe_label_value=SAFE_LABEL,
):
    """Determine if a graph can be generated using Stage 7 availability rules."""
    if graph_type == "probability_trend":
        has_valid = any(is_complete_prediction_record(row) for row in samples)
        if not has_valid:
            return False, "Prediction data not available"
        return True, None

    if graph_type == "parameter_trend":
        display_name = PARAMETER_DISPLAY_NAMES[parameter_name]
        has_valid = any(is_valid_number(row.get(parameter_name)) for row in samples)
        if not has_valid:
            return False, f"No {display_name} measurements available"
        return True, None

    if graph_type == "turbidity_trend":
        has_valid = any(is_valid_number(row.get("Turbidity")) for row in samples)
        if not has_valid:
            return False, "No Turbidity measurements available"
        return True, None

    if graph_type == "prediction_distribution":
        has_predicted = any(
            classify_prediction_record(row)["state"] in ("complete", "incomplete_target_only")
            for row in samples
        )
        if not has_predicted:
            return False, "No predicted samples"
        if not class_mapping_verified or safe_label_value is None:
            return False, "Prediction class mapping not verified"
        return True, None

    raise ValueError(f"Unsupported graph_type: {graph_type}")


def generate_graph_for_identity(
    samples,
    district_id,
    water_body_name,
    source,
    graph_type,
    parameter_name,
    data_hash,
    class_mapping_verified=CLASS_MAPPING_VERIFIED,
    safe_label_value=SAFE_LABEL,
):
    """Invoke the matching Matplotlib generator function for one graph identity."""
    if graph_type == "probability_trend":
        return generate_probability_trend(
            samples, district_id, water_body_name, source, data_hash=data_hash
        )
    if graph_type == "parameter_trend":
        return generate_parameter_trend(
            samples,
            parameter_name,
            district_id,
            water_body_name,
            source,
            data_hash=data_hash,
        )
    if graph_type == "prediction_distribution":
        return generate_prediction_distribution(
            samples,
            district_id,
            water_body_name,
            source,
            class_mapping_verified=class_mapping_verified,
            safe_label_value=safe_label_value,
            data_hash=data_hash,
        )
    if graph_type == "turbidity_trend":
        return generate_turbidity_trend(
            samples, district_id, water_body_name, source, data_hash=data_hash
        )
    raise ValueError(f"Unsupported graph_type: {graph_type}")


def build_unavailable_response(graph_type, parameter_name, message):
    """Build a consistent unavailable graph response dict."""
    result = {
        "available": False,
        "cache_hit": False,
        "image_url": None,
        "message": message,
    }
    if graph_type == "parameter_trend":
        result["parameter"] = parameter_name
        result["display_name"] = PARAMETER_DISPLAY_NAMES[parameter_name]
    elif graph_type == "turbidity_trend":
        result["parameter"] = "Turbidity"
        result["display_name"] = PARAMETER_DISPLAY_NAMES["Turbidity"]
    return result


def get_or_create_report(
    samples,
    district_id,
    water_body_name,
    source,
    graph_type,
    parameter_name="",
    class_mapping_verified=CLASS_MAPPING_VERIFIED,
    safe_label_value=SAFE_LABEL,
):
    """Reuse a valid cached PNG matching data_hash, or regenerate and upsert MySQL."""
    # Parameter_name must be empty string for non-parameter_trend graphs.
    effective_param = parameter_name if graph_type == "parameter_trend" else ""

    # Step 2: Check availability before any caching or PNG creation.
    is_available, unavailable_msg = check_graph_availability(
        samples=samples,
        graph_type=graph_type,
        parameter_name=effective_param,
        class_mapping_verified=class_mapping_verified,
        safe_label_value=safe_label_value,
    )
    if not is_available:
        return build_unavailable_response(graph_type, effective_param, unavailable_msg)

    # Step 3: Compute deterministic SHA-256 data hash.
    current_hash = compute_graph_data_hash(
        samples=samples,
        district_id=district_id,
        water_body_name=water_body_name,
        source=source,
        graph_type=graph_type,
        parameter_name=effective_param,
        class_mapping_verified=class_mapping_verified,
        safe_label_value=safe_label_value,
    )

    identity = (
        int(district_id),
        water_body_name,
        source,
        graph_type,
        effective_param,
    )
    identity_lock = get_identity_lock(identity)

    with identity_lock:
        # Steps 4 & 5: Look up cached record and verify hash + valid PNG file on disk.
        cached = get_historical_report(
            district_id=district_id,
            water_body_name=water_body_name,
            source=source,
            graph_type=graph_type,
            parameter_name=effective_param,
        )
        if cached and cached.get("data_hash") == current_hash:
            safe_path = resolve_safe_report_path(cached.get("image_path"))
            if is_valid_png_file(safe_path):
                response = {
                    "available": True,
                    "cache_hit": True,
                    "image_url": build_versioned_image_url(cached["image_path"], safe_path),
                    "message": None,
                }
                if graph_type == "parameter_trend":
                    response["parameter"] = effective_param
                    response["display_name"] = PARAMETER_DISPLAY_NAMES[effective_param]
                elif graph_type == "turbidity_trend":
                    response["parameter"] = "Turbidity"
                    response["display_name"] = PARAMETER_DISPLAY_NAMES["Turbidity"]
                return response

        # Step 6: Cache miss, hash mismatch, or missing/corrupt PNG -> regenerate.
        generated = generate_graph_for_identity(
            samples=samples,
            district_id=district_id,
            water_body_name=water_body_name,
            source=source,
            graph_type=graph_type,
            parameter_name=effective_param,
            data_hash=current_hash,
            class_mapping_verified=class_mapping_verified,
            safe_label_value=safe_label_value,
        )

        if not generated.get("available") or not generated.get("image_path"):
            return build_unavailable_response(
                graph_type,
                effective_param,
                generated.get("message") or "Graph not available",
            )

        safe_new_path = resolve_safe_report_path(generated["image_path"])
        if not is_valid_png_file(safe_new_path):
            raise RuntimeError("Generated graph PNG failed file validation.")

        # Step 7: Store/update historical_reports only after PNG is verified on disk.
        upsert_historical_report(
            district_id=district_id,
            water_body_name=water_body_name,
            source=source,
            graph_type=graph_type,
            parameter_name=effective_param,
            image_path=generated["image_path"],
            data_hash=current_hash,
        )

        generated["image_url"] = build_versioned_image_url(generated["image_path"], safe_new_path)
        generated.pop("image_path", None)
        generated["cache_hit"] = False
        return generated


def get_or_create_all_reports(samples, district_id, water_body_name, source, parameter_name="pH"):
    """Return cached or newly generated results for all four historical graphs."""
    return {
        "probability_trend": get_or_create_report(
            samples, district_id, water_body_name, source, "probability_trend"
        ),
        "parameter_trend": get_or_create_report(
            samples, district_id, water_body_name, source, "parameter_trend", parameter_name
        ),
        "prediction_distribution": get_or_create_report(
            samples, district_id, water_body_name, source, "prediction_distribution"
        ),
        "turbidity_trend": get_or_create_report(
            samples, district_id, water_body_name, source, "turbidity_trend"
        ),
    }
