"""
Stage 9B dry-run batch prediction and prediction-state audit CLI.

Enforces clean prediction eligibility:
    Target IS NULL AND Probability_Safe IS NULL AND Prediction_Status = 'Not Predicted'
separates already-complete, reconciliation, incomplete, and inconsistent records,
and performs ML dry-run inference without modifying MySQL.
"""

import argparse
from pathlib import Path
import sys
import time

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.database import (
    CLASS_MAPPING_VERIFIED,
    SAFE_LABEL,
    UNSAFE_LABEL,
    classify_district,
    classify_prediction_record,
    get_db_connection,
)
from ml.model_loader import (
    EXPECTED_FEATURE_NAMES,
    EXPECTED_MODEL_SHA256,
    compute_file_sha256,
    load_water_quality_model,
    predict_water_quality_batch,
)

# Parameterized eligibility query enforcing all three clean-pending conditions.
ELIGIBLE_PENDING_QUERY = """
    SELECT
        s.Sample_ID,
        s.district_id,
        d.district_name,
        s.Water_Body_Name,
        s.Source,
        s.Sample_Date,
        s.pH,
        s.Iron,
        s.Nitrate,
        s.Chloride,
        s.`Lead`,
        s.Zinc,
        s.Color,
        s.Turbidity,
        s.Fluoride,
        s.Copper,
        s.Odor,
        s.Sulfate,
        s.Conductivity,
        s.Chlorine,
        s.Manganese,
        s.Total_Dissolved_Solids,
        s.Target,
        s.Probability_Safe,
        s.Prediction_Status
    FROM water_quality_samples AS s
    INNER JOIN districts AS d
        ON s.district_id = d.district_id
    WHERE s.Target IS NULL
      AND s.Probability_Safe IS NULL
      AND s.Prediction_Status = %s
    ORDER BY s.Sample_ID ASC
"""

# Explicit non-* read-only audit query to separate complete, incomplete, and inconsistent rows.
AUDIT_STATUS_QUERY = """
    SELECT
        s.Sample_ID,
        s.district_id,
        d.district_name,
        s.Water_Body_Name,
        s.Source,
        s.Sample_Date,
        s.Target,
        s.Probability_Safe,
        s.Prediction_Status
    FROM water_quality_samples AS s
    INNER JOIN districts AS d
        ON s.district_id = d.district_id
    ORDER BY s.Sample_ID ASC
"""

# Reserved for Stage 9C transactional database updates (NOT executed in Stage 9B).
STAGE_9C_UPDATE_SQL = """
    UPDATE water_quality_samples
    SET Target = %s,
        Probability_Safe = %s,
        Prediction_Status = 'Predicted'
    WHERE Sample_ID = %s
      AND Target IS NULL
      AND Probability_Safe IS NULL
      AND Prediction_Status = 'Not Predicted';
"""


def fetch_eligible_pending_samples():
    """Retrieve clean pending rows where Target IS NULL, Probability_Safe IS NULL, Prediction_Status='Not Predicted'."""
    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)
    try:
        cursor.execute(ELIGIBLE_PENDING_QUERY, ("Not Predicted",))
        return cursor.fetchall()
    finally:
        cursor.close()
        connection.close()


def fetch_audit_records():
    """Retrieve existing prediction status fields with an explicit column list."""
    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)
    try:
        cursor.execute(AUDIT_STATUS_QUERY)
        return cursor.fetchall()
    finally:
        cursor.close()
        connection.close()


def partition_audit_records(records):
    """Group sample rows into clean pending, complete, reconciliation, incomplete, and inconsistent buckets."""
    buckets = {
        "clean_pending": [],
        "complete": [],
        "reconcile_status_needed": [],
        "incomplete_target_only": [],
        "inconsistent_probability_only": [],
        "inconsistent_predicted_missing": [],
        "inconsistent_invalid": [],
    }
    for row in records:
        diag = classify_prediction_record(row)
        buckets[diag["state"]].append((row, diag))
    return buckets


def fetch_all_districts():
    """Retrieve all 33 districts ordered by district_id for dry-run aggregation."""
    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)
    try:
        cursor.execute(
            "SELECT district_id, district_name FROM districts ORDER BY district_id ASC"
        )
        return cursor.fetchall()
    finally:
        cursor.close()
        connection.close()


def select_small_batch_records(pending_samples, limit=5):
    """Select an initial small batch containing both Ground and Lake sources."""
    selected = []
    seen_ids = set()

    for source_name in ("Lake", "Ground"):
        for row in pending_samples:
            if row["Source"] == source_name and row["Sample_ID"] not in seen_ids:
                selected.append(row)
                seen_ids.add(row["Sample_ID"])
                break

    for row in pending_samples:
        if len(selected) >= limit:
            break
        if row["Sample_ID"] not in seen_ids:
            selected.append(row)
            seen_ids.add(row["Sample_ID"])

    selected.sort(key=lambda r: int(r["Sample_ID"]))
    return selected


def format_prepared_feature_dict(feature_row):
    """Return the exact 18 prepared feature values keyed by model feature name."""
    return {
        col: (int(feature_row[col]) if col in ("Color", "Source_Ground", "Source_Lake") else float(feature_row[col]))
        for col in EXPECTED_FEATURE_NAMES
    }


def print_sample_prediction_details(sample_row, feature_row, prediction_row):
    """Print complete 18-feature DataFrame input and outputs for one sample."""
    prepared = format_prepared_feature_dict(feature_row)
    print(
        f"  Sample_ID={sample_row['Sample_ID']} | District={sample_row['district_name']} "
        f"| Water_Body={sample_row['Water_Body_Name']} | Source={sample_row['Source']}"
    )
    print(f"    Prepared 18-Feature DataFrame Row: {prepared}")
    print(
        f"    Predicted Target={prediction_row['predicted_target']} "
        f"({prediction_row['predicted_label']}) | "
        f"Probability_Safe={prediction_row['probability_safe']:.6f} | "
        f"Probability_Unsafe={prediction_row['probability_unsafe']:.6f}"
    )


def print_audit_summary(audit_buckets):
    """Report eligible, skipped, reconciliation, incomplete, and inconsistent records separately."""
    print("=== Prediction Eligibility & State Audit (Read-Only) ===")
    print(f"Clean pending (eligible)          : {len(audit_buckets['clean_pending'])}")
    print(f"Complete predicted (skipped)      : {len(audit_buckets['complete'])}")
    print(f"Status reconciliation needed      : {len(audit_buckets['reconcile_status_needed'])}")
    print(f"Incomplete (Target only)          : {len(audit_buckets['incomplete_target_only'])}")
    print(f"Inconsistent (Prob only)          : {len(audit_buckets['inconsistent_probability_only'])}")
    print(f"Inconsistent (Predicted, NULLs)   : {len(audit_buckets['inconsistent_predicted_missing'])}")
    print(f"Inconsistent (Invalid values)     : {len(audit_buckets['inconsistent_invalid'])}")

    for key in (
        "reconcile_status_needed",
        "incomplete_target_only",
        "inconsistent_probability_only",
        "inconsistent_predicted_missing",
        "inconsistent_invalid",
    ):
        for row, diag in audit_buckets[key]:
            print(
                f"  [{diag['expected_status']}] Sample_ID={row['Sample_ID']} | "
                f"Target={row['Target']} | Probability_Safe={row['Probability_Safe']} | "
                f"Status={row['Prediction_Status']} | Reason: {diag['reason']}"
            )


def run_small_batch_dry_run(model_bundle, pending_samples, limit=5):
    """Run small-batch dry-run prediction showing complete 18-feature inputs and both classes if present."""
    if not pending_samples:
        print("No eligible clean pending samples found for small-batch dry run.")
        return

    small_records = select_small_batch_records(pending_samples, limit=limit)
    predictions, features_df = predict_water_quality_batch(model_bundle, small_records)

    print(f"\n=== Small-Batch Dry Run ({len(small_records)} Actual Eligible Pending Samples) ===")
    observed_targets = set()
    for idx, (sample_row, pred_row) in enumerate(zip(small_records, predictions)):
        assert pred_row["Sample_ID"] == int(sample_row["Sample_ID"])
        observed_targets.add(pred_row["predicted_target"])
        print_sample_prediction_details(sample_row, features_df.iloc[idx], pred_row)

    missing_targets = {SAFE_LABEL, UNSAFE_LABEL} - observed_targets
    if missing_targets:
        used_ids = {int(r["Sample_ID"]) for r in small_records}
        remaining = [r for r in pending_samples if int(r["Sample_ID"]) not in used_ids]
        if remaining:
            rem_preds, rem_df = predict_water_quality_batch(model_bundle, remaining)
            for idx, (sample_row, pred_row) in enumerate(zip(remaining, rem_preds)):
                if pred_row["predicted_target"] in missing_targets:
                    print(
                        f"\n  [Additional actual eligible sample demonstrating "
                        f"Target={pred_row['predicted_target']} ({pred_row['predicted_label']})]:"
                    )
                    print_sample_prediction_details(sample_row, rem_df.iloc[idx], pred_row)
                    missing_targets.remove(pred_row["predicted_target"])
                    if not missing_targets:
                        break


def run_full_dry_run(model_bundle, pending_samples, districts, total_table_rows=None):
    """Execute complete in-memory batch inference across all eligible pending samples."""
    total_retrieved = len(pending_samples)
    print(f"\n=== Complete Dry Run ({total_retrieved} Eligible Pending Samples, Read-Only) ===")

    if total_retrieved == 0:
        print("No eligible clean pending records exist. Model execution skipped.")
        return

    start_time = time.perf_counter()
    successful_preds = []
    failed_records = []

    try:
        batch_preds, _ = predict_water_quality_batch(model_bundle, pending_samples)
        for sample_row, pred_row in zip(pending_samples, batch_preds):
            assert pred_row["Sample_ID"] == int(sample_row["Sample_ID"])
            successful_preds.append((sample_row, pred_row))
    except Exception:
        for sample_row in pending_samples:
            try:
                single_preds, _ = predict_water_quality_batch(model_bundle, [sample_row])
                successful_preds.append((sample_row, single_preds[0]))
            except Exception as exc:
                failed_records.append((sample_row.get("Sample_ID"), str(exc)))

    elapsed_sec = time.perf_counter() - start_time
    total_processed = len(successful_preds) + len(failed_records)
    safe_count = sum(1 for _, p in successful_preds if p["predicted_target"] == SAFE_LABEL)
    unsafe_count = sum(1 for _, p in successful_preds if p["predicted_target"] == UNSAFE_LABEL)
    assert safe_count + unsafe_count == len(successful_preds)
    assert len(successful_preds) + len(failed_records) == total_processed

    safe_probs = [p["probability_safe"] for _, p in successful_preds]
    safe_pct = (safe_count / len(successful_preds) * 100.0) if successful_preds else 0.0
    unsafe_pct = (unsafe_count / len(successful_preds) * 100.0) if successful_preds else 0.0

    if total_table_rows is not None:
        print(f"Total table rows audited        : {total_table_rows}")
    print(f"Total eligible pending retrieved: {total_retrieved}")
    print(f"Total samples processed         : {total_processed}")
    print(f"Successful predictions          : {len(successful_preds)}")
    print(f"Failed predictions              : {len(failed_records)}")
    print(f"Safe predictions (Target=0)     : {safe_count} ({safe_pct:.2f}%)")
    print(f"Unsafe predictions (Target=1)   : {unsafe_count} ({unsafe_pct:.2f}%)")
    if safe_probs:
        print(f"Minimum Probability_Safe        : {min(safe_probs):.6f}")
        print(f"Maximum Probability_Safe        : {max(safe_probs):.6f}")
        print(f"Average Probability_Safe        : {sum(safe_probs) / len(safe_probs):.6f}")
    print(f"Prediction execution time       : {elapsed_sec:.4f}s")
    print(f"Invalid inputs / outputs        : {len(failed_records)}")
    for sid, err in failed_records:
        print(f"  FAILED Sample_ID={sid}: {err}")

    preds_by_district = {}
    for sample_row, pred_row in successful_preds:
        did = int(sample_row["district_id"])
        preds_by_district.setdefault(did, []).append(pred_row["probability_safe"])

    totals = {"Safe": 0, "Moderate": 0, "Critical": 0, "Unclassified": 0}
    print(
        "\n=== In-Memory District Dry-Run Classification Analysis "
        "(Preliminary Model Outputs Only — Not Ground-Truth Safety Certification) ==="
    )
    print(
        f"{'District':26s} | {'Samples':7s} | {'Valid':5s} | {'Avg Safe':10s} | {'Avg Unsafe':10s} | {'Classification'}"
    )
    print("-" * 86)

    for d in districts:
        did = int(d["district_id"])
        probs = preds_by_district.get(did, [])
        valid_count = len(probs)
        recorded_count = sum(1 for r in pending_samples if int(r["district_id"]) == did)
        if valid_count > 0:
            avg_safe = sum(probs) / valid_count
            avg_unsafe = 1.0 - avg_safe
            classification = classify_district(avg_safe)
            avg_safe_str = f"{avg_safe:.6f}"
            avg_unsafe_str = f"{avg_unsafe:.6f}"
        else:
            classification = classify_district(None)
            avg_safe_str = "N/A"
            avg_unsafe_str = "N/A"
        totals[classification] += 1
        print(
            f"{d['district_name']:26s} | {recorded_count:7d} | {valid_count:5d} | "
            f"{avg_safe_str:10s} | {avg_unsafe_str:10s} | {classification}"
        )

    print("-" * 86)
    print(
        f"District Summary (Total={len(districts)}): "
        f"Safe={totals['Safe']}, Moderate={totals['Moderate']}, "
        f"Critical={totals['Critical']}, Unclassified={totals['Unclassified']}"
    )


def parse_args():
    """Parse CLI arguments for dry-run Stage 9B prediction inspection."""
    parser = argparse.ArgumentParser(
        description="Stage 9B dry-run batch predictor for Telangana water quality samples."
    )
    parser.add_argument(
        "--mode",
        choices=("small-batch", "full", "all"),
        default="all",
        help="Dry-run scope: small-batch (default N=5), full (all eligible), or all (both).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of eligible pending samples to inspect in small-batch dry run (default: 5).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Disabled in Stage 9B. Database updates require explicit Stage 9C approval.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.apply:
        raise RuntimeError(
            "Database updates are disabled in Stage 9B. Run in dry-run mode only until Stage 9C approval."
        )
    if args.limit <= 0:
        raise ValueError("--limit must be a positive integer.")

    print(f"Live backend CLASS_MAPPING_VERIFIED (must remain False in Stage 9B): {CLASS_MAPPING_VERIFIED}")

    audit_rows = fetch_audit_records()
    audit_buckets = partition_audit_records(audit_rows)
    print_audit_summary(audit_buckets)

    eligible_samples = fetch_eligible_pending_samples()
    eligible_ids = [int(r["Sample_ID"]) for r in eligible_samples]
    audit_clean_ids = [int(r["Sample_ID"]) for r, _ in audit_buckets["clean_pending"]]
    assert eligible_ids == audit_clean_ids, (
        "SQL 3-condition eligibility query diverged from centralized prediction state audit."
    )

    if not eligible_samples:
        print(
            "\nNo eligible clean pending records exist "
            "(Target IS NULL AND Probability_Safe IS NULL AND Prediction_Status = 'Not Predicted'). "
            "Exiting cleanly without loading model."
        )
        return

    print("\n=== Loading Trained Model Once ===")
    model_bundle = load_water_quality_model()
    print(f"Model path       : {model_bundle['model_path']}")
    print(f"SHA-256 verified : {model_bundle['sha256']}")
    print(f"Model class      : {model_bundle['model_class']}")
    print(f"n_estimators     : {model_bundle['n_estimators']}")
    print(f"n_features_in_   : {model_bundle['n_features_in']}")
    print(f"classes_         : {model_bundle['classes']} (Safe=0 -> col {model_bundle['safe_proba_index']}, Unsafe=1 -> col {model_bundle['unsafe_proba_index']})")
    print(f"Load warnings    : {len(model_bundle['warnings'])}")

    districts = fetch_all_districts()

    if args.mode in ("small-batch", "all"):
        run_small_batch_dry_run(model_bundle, eligible_samples, limit=args.limit)

    if args.mode in ("full", "all"):
        run_full_dry_run(
            model_bundle,
            eligible_samples,
            districts,
            total_table_rows=len(audit_rows),
        )

    post_sha = compute_file_sha256(model_bundle["model_path"])
    assert post_sha == EXPECTED_MODEL_SHA256
    print(f"\nPost-test model SHA-256 unchanged: {post_sha}")
    print("Dry run complete. Database was NOT modified.")


if __name__ == "__main__":
    main()
