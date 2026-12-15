"""
Stage 9C on-demand ML prediction service with permanent MySQL storage.

Lazily loads ml/models/water_quality_model.pkl once per backend process only when
clean pending samples exist in the requested scope, reuses ml/model_loader.py and
backend/database.py helpers, updates MySQL in short atomic transactions, and
synchronizes concurrent district/location prediction requests.

Single-worker note: _MODEL_LOAD_LOCK and _PREDICTION_LOCK coordinate concurrent
requests within a single Uvicorn worker process; multi-worker deployments also
rely on the guarded SQL WHERE conditions to prevent duplicate writes/overwrites.
"""

import threading

from backend.database import (
    CLASS_MAPPING_VERIFIED,
    SAFE_LABEL,
    UNSAFE_LABEL,
    RuntimeResourceMismatchError,
    get_db_connection,
    get_district_record,
)
from ml.model_loader import (
    compute_file_sha256,
    load_water_quality_model,
    predict_water_quality_batch,
    resolve_model_path,
)
from ml.predict_samples import (
    STAGE_9C_UPDATE_SQL,
    partition_audit_records,
)

_MODEL_BUNDLE = None
_MODEL_LOAD_LOCK = threading.Lock()
_PREDICTION_LOCK = threading.Lock()

DISTRICT_SCOPED_SELECT_SQL = """
    SELECT
        s.Sample_ID,
        s.district_id,
        d.district_name,
        s.Water_Body_Name,
        s.Source,
        s.Sample_Date,
        s.`pH`,
        s.`Iron`,
        s.`Nitrate`,
        s.`Chloride`,
        s.`Lead`,
        s.`Zinc`,
        s.`Color`,
        s.`Turbidity`,
        s.`Fluoride`,
        s.`Copper`,
        s.`Odor`,
        s.`Sulfate`,
        s.`Conductivity`,
        s.`Chlorine`,
        s.`Manganese`,
        s.`Total_Dissolved_Solids`,
        s.Target,
        s.Probability_Safe,
        s.Prediction_Status
    FROM water_quality_samples AS s
    INNER JOIN districts AS d
        ON s.district_id = d.district_id
    WHERE s.district_id = %s
    ORDER BY s.Sample_Date ASC, s.Sample_ID ASC
"""

WATER_BODY_SCOPED_SELECT_SQL = """
    SELECT
        s.Sample_ID,
        s.district_id,
        d.district_name,
        s.Water_Body_Name,
        s.Source,
        s.Sample_Date,
        s.`pH`,
        s.`Iron`,
        s.`Nitrate`,
        s.`Chloride`,
        s.`Lead`,
        s.`Zinc`,
        s.`Color`,
        s.`Turbidity`,
        s.`Fluoride`,
        s.`Copper`,
        s.`Odor`,
        s.`Sulfate`,
        s.`Conductivity`,
        s.`Chlorine`,
        s.`Manganese`,
        s.`Total_Dissolved_Solids`,
        s.Target,
        s.Probability_Safe,
        s.Prediction_Status
    FROM water_quality_samples AS s
    INNER JOIN districts AS d
        ON s.district_id = d.district_id
    WHERE s.district_id = %s
      AND s.Water_Body_Name = %s
      AND s.Source = %s
    ORDER BY s.Sample_Date ASC, s.Sample_ID ASC
"""

RECONCILE_STATUS_SQL = """
    UPDATE water_quality_samples
    SET Prediction_Status = 'Predicted'
    WHERE Sample_ID = %s
      AND Target IN (0, 1)
      AND Probability_Safe IS NOT NULL
      AND Probability_Safe >= 0
      AND Probability_Safe <= 1
      AND Prediction_Status = 'Not Predicted';
"""


def verify_loaded_model_consistency(model_bundle=None):
    """
    Fail closed if a loaded RandomForest model bundle diverges from the PKL file on disk.

    Raises RuntimeResourceMismatchError when the file SHA-256 changes after loading.
    """
    target_bundle = model_bundle if model_bundle is not None else _MODEL_BUNDLE
    if target_bundle is None:
        return None
    loaded_path = target_bundle.get("model_path")
    loaded_sha = target_bundle.get("sha256")
    if not loaded_path or not loaded_sha:
        raise RuntimeResourceMismatchError(
            "Loaded model bundle lacks path or SHA-256 provenance; restart required."
        )
    disk_sha = compute_file_sha256(resolve_model_path(loaded_path))
    if disk_sha != loaded_sha:
        raise RuntimeResourceMismatchError(
            f"Loaded Random Forest model SHA-256 ({loaded_sha[:12]}...) no longer matches "
            f"file on disk ({disk_sha[:12]}...); application restart is required."
        )
    return loaded_sha


def get_cached_model_bundle(verify_consistency=True):
    """Load the verified RandomForest PKL once on first need and verify consistency."""
    global _MODEL_BUNDLE
    if _MODEL_BUNDLE is not None:
        if verify_consistency:
            verify_loaded_model_consistency(_MODEL_BUNDLE)
        return _MODEL_BUNDLE
    with _MODEL_LOAD_LOCK:
        if _MODEL_BUNDLE is None:
            _MODEL_BUNDLE = load_water_quality_model()
        elif verify_consistency:
            verify_loaded_model_consistency(_MODEL_BUNDLE)
    return _MODEL_BUNDLE


def reset_cached_model_bundle():
    """Reset the in-memory cached model reference (used only by isolated tests)."""
    global _MODEL_BUNDLE
    with _MODEL_LOAD_LOCK:
        _MODEL_BUNDLE = None


def _fetch_scoped_rows(cursor, district_id, water_body_name=None, source=None):
    """Fetch explicit-column sample records strictly scoped to a district or location."""
    if water_body_name is None:
        cursor.execute(DISTRICT_SCOPED_SELECT_SQL, (int(district_id),))
    else:
        cursor.execute(
            WATER_BODY_SCOPED_SELECT_SQL,
            (int(district_id), water_body_name, source),
        )
    return cursor.fetchall()


def _run_read_phase(district_id, water_body_name, source, connection_factory, external_connection):
    """Read district record and scoped sample rows cleanly, keeping transactions short."""
    owns_conn = external_connection is None
    connection = external_connection if not owns_conn else connection_factory()
    cursor = connection.cursor(dictionary=True)
    try:
        district = get_district_record(cursor, int(district_id))
        if district is None:
            return None, []
        rows = _fetch_scoped_rows(
            cursor, district_id, water_body_name=water_body_name, source=source
        )
        return district, rows
    finally:
        cursor.close()
        if owns_conn:
            connection.close()


def _predict_for_scope(
    district_id,
    water_body_name=None,
    source=None,
    connection_factory=None,
    commit=True,
    external_connection=None,
):
    """Run scoped eligibility checks, lazy ML inference, and short transactional MySQL updates."""
    if not CLASS_MAPPING_VERIFIED:
        raise RuntimeError(
            "CLASS_MAPPING_VERIFIED must be True before writing on-demand predictions."
        )
    if connection_factory is None:
        connection_factory = get_db_connection

    owns_conn = external_connection is None

    with _PREDICTION_LOCK:
        # Phase 1: Recheck scoped sample rows after acquiring _PREDICTION_LOCK.
        district, scoped_rows = _run_read_phase(
            district_id, water_body_name, source, connection_factory, external_connection
        )
        if district is None:
            return {"error": "district_not_found"}
        if water_body_name is not None and not scoped_rows:
            return {"error": "location_not_found"}

        buckets = partition_audit_records(scoped_rows)
        pending_rows = [row for row, _ in buckets["clean_pending"]]
        reconcile_rows = [row for row, _ in buckets["reconcile_status_needed"]]

        # Phase 2: Run ML inference outside any open MySQL write lock.
        model_executed = False
        generated_predictions = []
        if pending_rows:
            model_bundle = get_cached_model_bundle()
            generated_predictions, _ = predict_water_quality_batch(
                model_bundle, pending_rows
            )
            model_executed = True

            if len(generated_predictions) != len(pending_rows):
                raise RuntimeError("Generated prediction count mismatch.")
            for sample_row, pred in zip(pending_rows, generated_predictions):
                if int(pred["Sample_ID"]) != int(sample_row["Sample_ID"]):
                    raise RuntimeError("Sample_ID prediction alignment mismatch.")
                if int(pred["predicted_target"]) not in (SAFE_LABEL, UNSAFE_LABEL):
                    raise ValueError("Generated Target outside verified {0, 1} labels.")

        # Phase 3: Short write transaction (if updates exist) and fresh DB read.
        newly_predicted_count = 0
        skipped_concurrent_count = 0
        reconciled_count = 0

        if not generated_predictions and not reconcile_rows:
            updated_rows = scoped_rows
        else:
            connection = external_connection if not owns_conn else connection_factory()
            cursor = connection.cursor(dictionary=True)
            try:
                for sample_row, pred in zip(pending_rows, generated_predictions):
                    cursor.execute(
                        STAGE_9C_UPDATE_SQL,
                        (
                            int(pred["predicted_target"]),
                            float(pred["probability_safe"]),
                            int(sample_row["Sample_ID"]),
                        ),
                    )
                    if cursor.rowcount == 1:
                        newly_predicted_count += 1
                    elif cursor.rowcount == 0:
                        skipped_concurrent_count += 1
                    else:
                        raise RuntimeError(
                            f"Unexpected rowcount {cursor.rowcount} updating Sample_ID={sample_row['Sample_ID']}"
                        )

                for rec_row in reconcile_rows:
                    cursor.execute(RECONCILE_STATUS_SQL, (int(rec_row["Sample_ID"]),))
                    if cursor.rowcount == 1:
                        reconciled_count += 1

                if commit:
                    connection.commit()

                updated_rows = _fetch_scoped_rows(
                    cursor, district_id, water_body_name=water_body_name, source=source
                )
            except Exception:
                try:
                    connection.rollback()
                except Exception:
                    pass
                raise
            finally:
                cursor.close()
                if owns_conn:
                    connection.close()

        post_buckets = partition_audit_records(updated_rows)
        diagnostics = []
        for state_key in (
            "incomplete_target_only",
            "inconsistent_probability_only",
            "inconsistent_predicted_missing",
            "inconsistent_invalid",
        ):
            for row, diag in post_buckets[state_key]:
                diagnostics.append({
                    "sample_id": int(row["Sample_ID"]),
                    "expected_status": diag["expected_status"],
                    "reason": diag["reason"],
                })

        return {
            "district_id": int(district["district_id"]),
            "district_name": district["district_name"],
            "water_body_name": water_body_name,
            "source": source,
            "model_executed": model_executed,
            "newly_predicted_count": newly_predicted_count,
            "reconciled_count": reconciled_count,
            "skipped_concurrent_count": skipped_concurrent_count,
            "reused_complete_count": len(buckets["complete"]),
            "complete_prediction_count": len(post_buckets["complete"]),
            "incomplete_count": len(post_buckets["incomplete_target_only"]),
            "inconsistent_count": (
                len(post_buckets["inconsistent_probability_only"])
                + len(post_buckets["inconsistent_predicted_missing"])
                + len(post_buckets["inconsistent_invalid"])
            ),
            "diagnostics": diagnostics,
            "samples": updated_rows,
        }


def predict_district_samples(
    district_id,
    connection_factory=None,
    commit=True,
    external_connection=None,
):
    """Execute scoped on-demand predictions for all eligible pending rows in a district."""
    return _predict_for_scope(
        district_id=district_id,
        water_body_name=None,
        source=None,
        connection_factory=connection_factory,
        commit=commit,
        external_connection=external_connection,
    )


def predict_water_body_samples(
    district_id,
    water_body_name,
    source,
    connection_factory=None,
    commit=True,
    external_connection=None,
):
    """Execute scoped on-demand predictions for eligible rows of one district location."""
    return _predict_for_scope(
        district_id=district_id,
        water_body_name=water_body_name,
        source=source,
        connection_factory=connection_factory,
        commit=commit,
        external_connection=external_connection,
    )
