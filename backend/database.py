import math
import os
from pathlib import Path
import mysql.connector

# Build the path to the .env file in the project root folder.
BASE_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = BASE_DIR / ".env"


class RuntimeResourceMismatchError(RuntimeError):
    """Raised fail-closed when loaded ML/KB resources diverge from files on disk."""

# Application-defined district classification thresholds (not official drinking water standards).
SAFE_THRESHOLD = 0.75
MODERATE_THRESHOLD = 0.40

# Verified model class mapping enabled in Stage 9C.
CLASS_MAPPING_VERIFIED = True
SAFE_LABEL = 0
UNSAFE_LABEL = 1
CLASS_LABELS = {
    SAFE_LABEL: "Safe",
    UNSAFE_LABEL: "Unsafe",
}

# Explicit allowlist of the 16 approved water quality input parameter columns.
PARAMETER_DISPLAY_NAMES = {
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
    "Total_Dissolved_Solids": "Total Dissolved Solids",
}

MONTH_NAMES = {
    1: "Jan",
    2: "Feb",
    3: "Mar",
    4: "Apr",
    5: "May",
    6: "Jun",
    7: "Jul",
    8: "Aug",
    9: "Sep",
    10: "Oct",
    11: "Nov",
    12: "Dec",
}


def load_env_file():
    """Read key=value pairs from .env into os.environ if not already set."""
    if not ENV_FILE.exists():
        return

    with open(ENV_FILE, "r", encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()

            # Skip empty lines and comment lines.
            if not line or line.startswith("#") or "=" not in line:
                continue

            # Split only on the first "=" so passwords containing "=" still work.
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")

            if key and key not in os.environ:
                os.environ[key] = value


def get_db_connection():
    """Create and return a new connection to the MySQL database."""
    load_env_file()

    host = os.environ.get("DB_HOST", "localhost")
    port = int(os.environ.get("DB_PORT", "3306"))
    user = os.environ.get("DB_USER", "")
    password = os.environ.get("DB_PASSWORD", "")
    database = os.environ.get("DB_NAME", "")

    if not user or not database:
        raise ValueError("DB_USER and DB_NAME must be configured in .env")

    connection = mysql.connector.connect(
        host=host,
        port=port,
        user=user,
        password=password,
        database=database,
    )
    return connection


def is_valid_probability(value):
    """Return True if value is a finite number between 0.0 and 1.0 inclusive."""
    if value is None or isinstance(value, bool):
        return False
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return False
    if math.isnan(numeric) or math.isinf(numeric):
        return False
    return 0.0 <= numeric <= 1.0


def is_valid_target(value):
    """Return True if Target is non-boolean 0 (Safe) or 1 (Unsafe)."""
    if value is None or isinstance(value, bool):
        return False
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return False
    if math.isnan(numeric) or math.isinf(numeric) or not numeric.is_integer():
        return False
    return int(numeric) in (SAFE_LABEL, UNSAFE_LABEL)


def classify_prediction_record(row):
    """Classify a sample's (Target, Probability_Safe, Prediction_Status) consistency state."""
    target_raw = row.get("Target")
    prob_raw = row.get("Probability_Safe")
    status_raw = row.get("Prediction_Status")

    target_is_null = target_raw is None
    prob_is_null = prob_raw is None
    target_valid = is_valid_target(target_raw)
    prob_valid = is_valid_probability(prob_raw)

    if status_raw not in ("Predicted", "Not Predicted"):
        return {
            "state": "inconsistent_invalid",
            "expected_status": "Inconsistent record",
            "reason": f"Unsupported Prediction_Status={status_raw!r}",
            "is_complete": False,
            "is_eligible_pending": False,
        }

    if not target_is_null and not target_valid:
        return {
            "state": "inconsistent_invalid",
            "expected_status": "Inconsistent record",
            "reason": f"Invalid Target={target_raw!r} (expected NULL, 0, or 1)",
            "is_complete": False,
            "is_eligible_pending": False,
        }

    if not prob_is_null and not prob_valid:
        return {
            "state": "inconsistent_invalid",
            "expected_status": "Inconsistent record",
            "reason": f"Invalid Probability_Safe={prob_raw!r} (must be finite in 0..1)",
            "is_complete": False,
            "is_eligible_pending": False,
        }

    if target_is_null and prob_is_null:
        if status_raw == "Not Predicted":
            return {
                "state": "clean_pending",
                "expected_status": "Not Predicted",
                "reason": "Clean pending record eligible for prediction",
                "is_complete": False,
                "is_eligible_pending": True,
            }
        return {
            "state": "inconsistent_predicted_missing",
            "expected_status": "Inconsistent record",
            "reason": "Prediction_Status is 'Predicted' but Target and Probability_Safe are NULL",
            "is_complete": False,
            "is_eligible_pending": False,
        }

    if target_valid and prob_valid:
        if status_raw == "Predicted":
            return {
                "state": "complete",
                "expected_status": "Predicted",
                "reason": "Complete and valid prediction",
                "is_complete": True,
                "is_eligible_pending": False,
            }
        return {
            "state": "reconcile_status_needed",
            "expected_status": "Predicted (status reconciliation needed)",
            "reason": "Target and Probability_Safe are valid but Prediction_Status is 'Not Predicted'",
            "is_complete": False,
            "is_eligible_pending": False,
        }

    if target_valid and prob_is_null:
        return {
            "state": "incomplete_target_only",
            "expected_status": "Not Predicted — incomplete",
            "reason": "Target is valid but Probability_Safe is NULL",
            "is_complete": False,
            "is_eligible_pending": False,
        }

    return {
        "state": "inconsistent_probability_only",
        "expected_status": "Not Predicted — inconsistent" if status_raw == "Not Predicted" else "Inconsistent record",
        "reason": "Probability_Safe exists while Target is NULL",
        "is_complete": False,
        "is_eligible_pending": False,
    }


def is_complete_prediction_record(row):
    """Return True only when Prediction_Status='Predicted', Target in {0,1}, and valid Probability_Safe."""
    return classify_prediction_record(row)["is_complete"]


def classify_district(average_safe_probability):
    """Classify a district using its unrounded average safe probability."""
    if not is_valid_probability(average_safe_probability):
        return "Unclassified"
    prob = float(average_safe_probability)
    if prob >= SAFE_THRESHOLD:
        return "Safe"
    if prob >= MODERATE_THRESHOLD:
        return "Moderate"
    return "Critical"


def format_district_summary_row(row):
    """Convert raw SQL aggregation values into a clean dictionary with classification."""
    raw_avg = row.get("average_safe_probability")
    total_samples = int(row.get("total_samples") or 0)
    valid_count = int(row.get("valid_prediction_count") or 0)

    raw_year = row.get("assessment_year")
    raw_month = row.get("assessment_month")
    assessment_year = int(raw_year) if raw_year is not None else None
    assessment_month = int(raw_month) if raw_month is not None else None
    assessment_month_label = (
        MONTH_NAMES.get(assessment_month) if assessment_month is not None else None
    )

    if total_samples > 0:
        prediction_coverage_percent = round((valid_count / total_samples) * 100.0, 1)
    else:
        prediction_coverage_percent = None

    if valid_count > 0 and is_valid_probability(raw_avg):
        unrounded_safe = float(raw_avg)
        classification = classify_district(unrounded_safe)
        avg_safe = round(unrounded_safe, 6)
        avg_unsafe = round(1.0 - unrounded_safe, 6)
    else:
        classification = "Unclassified"
        avg_safe = None
        avg_unsafe = None

    return {
        "district_id": int(row["district_id"]),
        "district_name": row["district_name"],
        "assessment_scope": "district_latest",
        "assessment_year": assessment_year,
        "assessment_month": assessment_month,
        "assessment_month_label": assessment_month_label,
        "recorded_samples": total_samples,
        "total_samples": total_samples,
        "predicted_samples": int(row.get("predicted_samples") or 0),
        "unpredicted_samples": int(row.get("unpredicted_samples") or 0),
        "valid_prediction_count": valid_count,
        "prediction_coverage_percent": prediction_coverage_percent,
        "average_safe_probability": avg_safe,
        "average_unsafe_probability": avg_unsafe,
        "classification": classification,
    }


def get_all_districts():
    """Retrieve all district IDs and names from the districts table."""
    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    try:
        query = """
            SELECT district_id, district_name
            FROM districts
            ORDER BY district_name ASC
        """
        cursor.execute(query)
        return cursor.fetchall()
    finally:
        cursor.close()
        connection.close()


def get_map_summary():
    """Retrieve latest-recorded-month water quality prediction summaries for all 33 districts."""
    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    try:
        query = """
            SELECT
                d.district_id,
                d.district_name,
                lp.latest_year AS assessment_year,
                lp.latest_month AS assessment_month,
                COUNT(w.Sample_ID) AS total_samples,
                COALESCE(SUM(CASE WHEN w.Prediction_Status = 'Predicted' THEN 1 ELSE 0 END), 0) AS predicted_samples,
                COALESCE(SUM(CASE WHEN w.Prediction_Status = 'Not Predicted' THEN 1 ELSE 0 END), 0) AS unpredicted_samples,
                COALESCE(SUM(
                    CASE
                        WHEN w.Prediction_Status = 'Predicted'
                         AND w.Target IN (0, 1)
                         AND w.Probability_Safe IS NOT NULL
                         AND w.Probability_Safe >= 0
                         AND w.Probability_Safe <= 1
                        THEN 1
                        ELSE 0
                    END
                ), 0) AS valid_prediction_count,
                AVG(
                    CASE
                        WHEN w.Prediction_Status = 'Predicted'
                         AND w.Target IN (0, 1)
                         AND w.Probability_Safe IS NOT NULL
                         AND w.Probability_Safe >= 0
                         AND w.Probability_Safe <= 1
                        THEN w.Probability_Safe
                        ELSE NULL
                    END
                ) AS average_safe_probability
            FROM districts d
            LEFT JOIN (
                SELECT
                    district_id,
                    YEAR(MAX(Sample_Date)) AS latest_year,
                    MONTH(MAX(Sample_Date)) AS latest_month
                FROM water_quality_samples
                WHERE Sample_Date IS NOT NULL
                GROUP BY district_id
            ) AS lp
                ON d.district_id = lp.district_id
            LEFT JOIN water_quality_samples w
                ON w.district_id = d.district_id
               AND w.Sample_Date IS NOT NULL
               AND YEAR(w.Sample_Date) = lp.latest_year
               AND MONTH(w.Sample_Date) = lp.latest_month
            GROUP BY d.district_id, d.district_name, lp.latest_year, lp.latest_month
            ORDER BY d.district_name ASC
        """
        cursor.execute(query)
        rows = cursor.fetchall()
        return [format_district_summary_row(row) for row in rows]
    finally:
        cursor.close()
        connection.close()


def get_district_summary(district_id):
    """Retrieve detailed latest-recorded-month water quality assessment for one district."""
    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    try:
        district = get_district_record(cursor, district_id)
        if district is None:
            return None

        cursor.execute(
            """
            SELECT
                YEAR(MAX(Sample_Date)) AS latest_year,
                MONTH(MAX(Sample_Date)) AS latest_month
            FROM water_quality_samples
            WHERE district_id = %s
              AND Sample_Date IS NOT NULL
            """,
            (district_id,),
        )
        period_row = cursor.fetchone() or {}
        latest_year = period_row.get("latest_year")
        latest_month = period_row.get("latest_month")

        if latest_year is None or latest_month is None:
            result = format_district_summary_row({
                "district_id": district["district_id"],
                "district_name": district["district_name"],
                "assessment_year": None,
                "assessment_month": None,
                "total_samples": 0,
                "predicted_samples": 0,
                "unpredicted_samples": 0,
                "valid_prediction_count": 0,
                "average_safe_probability": None,
            })
            result["distinct_locations"] = 0
            result["min_sample_date"] = None
            result["max_sample_date"] = None
            return result

        summary_query = """
            SELECT
                %s AS district_id,
                %s AS district_name,
                %s AS assessment_year,
                %s AS assessment_month,
                COUNT(w.Sample_ID) AS total_samples,
                COALESCE(SUM(CASE WHEN w.Prediction_Status = 'Predicted' THEN 1 ELSE 0 END), 0) AS predicted_samples,
                COALESCE(SUM(CASE WHEN w.Prediction_Status = 'Not Predicted' THEN 1 ELSE 0 END), 0) AS unpredicted_samples,
                COALESCE(SUM(
                    CASE
                        WHEN w.Prediction_Status = 'Predicted'
                         AND w.Target IN (0, 1)
                         AND w.Probability_Safe IS NOT NULL
                         AND w.Probability_Safe >= 0
                         AND w.Probability_Safe <= 1
                        THEN 1
                        ELSE 0
                    END
                ), 0) AS valid_prediction_count,
                AVG(
                    CASE
                        WHEN w.Prediction_Status = 'Predicted'
                         AND w.Target IN (0, 1)
                         AND w.Probability_Safe IS NOT NULL
                         AND w.Probability_Safe >= 0
                         AND w.Probability_Safe <= 1
                        THEN w.Probability_Safe
                        ELSE NULL
                    END
                ) AS average_safe_probability,
                MIN(w.Sample_Date) AS min_sample_date,
                MAX(w.Sample_Date) AS max_sample_date
            FROM water_quality_samples w
            WHERE w.district_id = %s
              AND w.Sample_Date IS NOT NULL
              AND YEAR(w.Sample_Date) = %s
              AND MONTH(w.Sample_Date) = %s
        """
        cursor.execute(
            summary_query,
            (
                int(district["district_id"]),
                district["district_name"],
                int(latest_year),
                int(latest_month),
                district_id,
                int(latest_year),
                int(latest_month),
            ),
        )
        row = cursor.fetchone()

        locations_query = """
            SELECT COUNT(*) AS distinct_locations
            FROM (
                SELECT DISTINCT Water_Body_Name, Source
                FROM water_quality_samples
                WHERE district_id = %s
                  AND Sample_Date IS NOT NULL
                  AND YEAR(Sample_Date) = %s
                  AND MONTH(Sample_Date) = %s
            ) AS district_locations
        """
        cursor.execute(locations_query, (district_id, int(latest_year), int(latest_month)))
        loc_row = cursor.fetchone()

        result = format_district_summary_row(row)
        result["distinct_locations"] = int(loc_row["distinct_locations"] or 0)
        result["min_sample_date"] = (
            row["min_sample_date"].isoformat() if row.get("min_sample_date") else None
        )
        result["max_sample_date"] = (
            row["max_sample_date"].isoformat() if row.get("max_sample_date") else None
        )
        return result
    finally:
        cursor.close()
        connection.close()


def get_district_record(cursor, district_id):
    """Fetch a single district row by ID, or None if it does not exist."""
    cursor.execute(
        "SELECT district_id, district_name FROM districts WHERE district_id = %s",
        (district_id,),
    )
    return cursor.fetchone()


def get_district_water_bodies(district_id):
    """Retrieve distinct Water_Body_Name and Source combinations for one district."""
    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    try:
        district = get_district_record(cursor, district_id)
        if district is None:
            return None

        query = """
            SELECT DISTINCT
                Water_Body_Name AS water_body_name,
                Source AS source
            FROM water_quality_samples
            WHERE district_id = %s
            ORDER BY Water_Body_Name ASC, Source ASC
        """
        cursor.execute(query, (district_id,))
        locations = cursor.fetchall()

        return {
            "district_id": int(district["district_id"]),
            "district_name": district["district_name"],
            "water_bodies": locations,
        }
    finally:
        cursor.close()
        connection.close()


def get_available_months(district_id, water_body_name, source, year=None):
    """Retrieve available years and chronological months with recorded samples."""
    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    try:
        district = get_district_record(cursor, district_id)
        if district is None:
            return {"error": "district_not_found"}

        years_query = """
            SELECT DISTINCT YEAR(Sample_Date) AS sample_year
            FROM water_quality_samples
            WHERE district_id = %s
              AND Water_Body_Name = %s
              AND Source = %s
            ORDER BY sample_year ASC
        """
        cursor.execute(years_query, (district_id, water_body_name, source))
        year_rows = cursor.fetchall()

        if not year_rows:
            return {"error": "location_not_found"}

        available_years = [int(r["sample_year"]) for r in year_rows]
        selected_year = available_years[0] if year is None else int(year)

        if selected_year not in available_years:
            return {
                "error": "year_not_found",
                "available_years": available_years,
            }

        months_query = """
            SELECT DISTINCT MONTH(Sample_Date) AS month_number
            FROM water_quality_samples
            WHERE district_id = %s
              AND Water_Body_Name = %s
              AND Source = %s
              AND YEAR(Sample_Date) = %s
            ORDER BY month_number ASC
        """
        cursor.execute(months_query, (district_id, water_body_name, source, selected_year))
        month_rows = cursor.fetchall()

        available_months = [
            {
                "month": int(r["month_number"]),
                "label": MONTH_NAMES[int(r["month_number"])],
            }
            for r in month_rows
        ]

        return {
            "district_id": int(district["district_id"]),
            "district_name": district["district_name"],
            "water_body_name": water_body_name,
            "source": source,
            "available_years": available_years,
            "selected_year": selected_year,
            "available_months": available_months,
        }
    finally:
        cursor.close()
        connection.close()


def get_historical_summary(district_id, water_body_name, source):
    """Retrieve recorded sample counts and date range for a selected sampling location."""
    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    try:
        district = get_district_record(cursor, district_id)
        if district is None:
            return {"error": "district_not_found"}

        query = """
            SELECT
                COUNT(Sample_ID) AS total_samples,
                COALESCE(SUM(CASE WHEN Prediction_Status = 'Predicted' THEN 1 ELSE 0 END), 0) AS predicted_samples,
                COALESCE(SUM(CASE WHEN Prediction_Status = 'Not Predicted' THEN 1 ELSE 0 END), 0) AS unpredicted_samples,
                MIN(Sample_Date) AS min_sample_date,
                MAX(Sample_Date) AS max_sample_date
            FROM water_quality_samples
            WHERE district_id = %s
              AND Water_Body_Name = %s
              AND Source = %s
        """
        cursor.execute(query, (district_id, water_body_name, source))
        row = cursor.fetchone()

        total_samples = int(row["total_samples"] or 0)
        if total_samples == 0:
            return {"error": "location_not_found"}

        return {
            "district_id": int(district["district_id"]),
            "district_name": district["district_name"],
            "water_body_name": water_body_name,
            "source": source,
            "total_samples": total_samples,
            "predicted_samples": int(row["predicted_samples"] or 0),
            "unpredicted_samples": int(row["unpredicted_samples"] or 0),
            "min_sample_date": (
                row["min_sample_date"].isoformat() if row.get("min_sample_date") else None
            ),
            "max_sample_date": (
                row["max_sample_date"].isoformat() if row.get("max_sample_date") else None
            ),
        }
    finally:
        cursor.close()
        connection.close()


def get_historical_samples(district_id, water_body_name, source):
    """Retrieve all chronological sample records for a selected water body."""
    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    try:
        district = get_district_record(cursor, district_id)
        if district is None:
            return {"error": "district_not_found"}

        query = """
            SELECT
                Sample_ID,
                Sample_Date,
                `pH`,
                `Iron`,
                `Nitrate`,
                `Chloride`,
                `Lead`,
                `Zinc`,
                `Color`,
                `Turbidity`,
                `Fluoride`,
                `Copper`,
                `Odor`,
                `Sulfate`,
                `Conductivity`,
                `Chlorine`,
                `Manganese`,
                `Total_Dissolved_Solids`,
                Target,
                Probability_Safe,
                Prediction_Status
            FROM water_quality_samples
            WHERE district_id = %s
              AND Water_Body_Name = %s
              AND Source = %s
            ORDER BY Sample_Date ASC, Sample_ID ASC
        """
        cursor.execute(query, (district_id, water_body_name, source))
        samples = cursor.fetchall()

        if not samples:
            return {"error": "location_not_found"}

        return {
            "district_id": int(district["district_id"]),
            "district_name": district["district_name"],
            "water_body_name": water_body_name,
            "source": source,
            "samples": samples,
        }
    finally:
        cursor.close()
        connection.close()


def get_historical_report(
    district_id,
    water_body_name,
    source,
    graph_type,
    parameter_name="",
):
    """Retrieve a cached report row by its unique 5-part graph identity."""
    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    try:
        query = """
            SELECT
                report_id,
                district_id,
                Water_Body_Name,
                Source,
                graph_type,
                parameter_name,
                image_path,
                data_hash,
                generated_at
            FROM historical_reports
            WHERE district_id = %s
              AND Water_Body_Name = %s
              AND Source = %s
              AND graph_type = %s
              AND parameter_name = %s
        """
        cursor.execute(
            query,
            (int(district_id), water_body_name, source, graph_type, parameter_name),
        )
        return cursor.fetchone()
    finally:
        cursor.close()
        connection.close()


def upsert_historical_report(
    district_id,
    water_body_name,
    source,
    graph_type,
    parameter_name,
    image_path,
    data_hash,
):
    """Insert or update a cached report record after successful PNG generation."""
    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    try:
        query = """
            INSERT INTO historical_reports (
                district_id,
                Water_Body_Name,
                Source,
                graph_type,
                parameter_name,
                image_path,
                data_hash,
                generated_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, CURRENT_TIMESTAMP)
            ON DUPLICATE KEY UPDATE
                image_path = VALUES(image_path),
                data_hash = VALUES(data_hash),
                generated_at = CURRENT_TIMESTAMP
        """
        cursor.execute(
            query,
            (
                int(district_id),
                water_body_name,
                source,
                graph_type,
                parameter_name,
                image_path,
                data_hash,
            ),
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        cursor.close()
        connection.close()


def get_monthly_prediction(district_id, water_body_name, source, year, month):
    """Retrieve recorded samples and stored prediction details for a selected month."""
    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    try:
        district = get_district_record(cursor, district_id)
        if district is None:
            return {"error": "district_not_found"}

        query = """
            SELECT
                Sample_ID,
                Target,
                Probability_Safe,
                Prediction_Status,
                Sample_Date
            FROM water_quality_samples
            WHERE district_id = %s
              AND Water_Body_Name = %s
              AND Source = %s
              AND YEAR(Sample_Date) = %s
              AND MONTH(Sample_Date) = %s
            ORDER BY Sample_Date ASC, Sample_ID ASC
        """
        cursor.execute(query, (district_id, water_body_name, source, year, month))
        rows = cursor.fetchall()

        if not rows:
            return {"error": "records_not_found"}

        recorded_samples = len(rows)
        predicted_samples = sum(
            1 for r in rows if r["Prediction_Status"] == "Predicted"
        )
        valid_rows = [r for r in rows if is_complete_prediction_record(r)]
        valid_count = len(valid_rows)
        target_only_rows = [
            r
            for r in rows
            if classify_prediction_record(r)["state"] == "incomplete_target_only"
        ]

        base_response = {
            "district_id": int(district["district_id"]),
            "district_name": district["district_name"],
            "assessment_scope": "water_body_month",
            "water_body_name": water_body_name,
            "source": source,
            "year": int(year),
            "month": int(month),
            "month_label": MONTH_NAMES[int(month)],
            "recorded_samples": recorded_samples,
            "predicted_samples": predicted_samples,
            "valid_prediction_count": valid_count,
            "class_mapping_verified": CLASS_MAPPING_VERIFIED,
            "selected_sample_id": int(rows[0]["Sample_ID"]) if recorded_samples == 1 else None,
            "sample_selection_ambiguous": recorded_samples > 1,
            "ambiguity_reason": (
                None
                if recorded_samples == 1
                else (
                    f"Multiple samples ({recorded_samples}) exist for this location, year, and month; "
                    "select a specific Sample_ID before generating AI recommendations."
                )
            ),
            "candidate_samples": [
                {
                    "sample_id": int(r["Sample_ID"]),
                    "sample_date": r["Sample_Date"].isoformat(),
                    "prediction_status": r["Prediction_Status"],
                }
                for r in rows
            ],
        }

        if valid_count == 0 and len(target_only_rows) == 1:
            sample = target_only_rows[0]
            target_val = int(sample["Target"])
            predicted_result = (
                CLASS_LABELS.get(target_val) if CLASS_MAPPING_VERIFIED else None
            )
            base_response.update({
                "prediction_available": True,
                "result_type": "target_only",
                "predicted_result": predicted_result,
                "water_quality_category": classify_district(None),
                "target_value": target_val,
                "target_counts": None,
                "safe_probability": None,
                "unsafe_probability": None,
                "message": "Classification available (probability unavailable)",
            })
            return base_response

        if valid_count == 0:
            base_response.update({
                "prediction_available": False,
                "result_type": "unavailable",
                "predicted_result": None,
                "water_quality_category": classify_district(None),
                "target_value": None,
                "target_counts": None,
                "safe_probability": None,
                "unsafe_probability": None,
                "message": "Prediction not available",
            })
            return base_response

        if valid_count == 1:
            sample = valid_rows[0]
            safe_prob = float(sample["Probability_Safe"])
            unsafe_prob = 1.0 - safe_prob
            category = classify_district(safe_prob)
            target_val = None if sample["Target"] is None else int(sample["Target"])
            predicted_result = (
                CLASS_LABELS.get(target_val)
                if CLASS_MAPPING_VERIFIED and target_val is not None
                else None
            )
            base_response.update({
                "prediction_available": True,
                "result_type": "single_sample",
                "predicted_result": predicted_result,
                "water_quality_category": category,
                "target_value": sample["Target"],
                "target_counts": None,
                "safe_probability": round(safe_prob, 6),
                "unsafe_probability": round(unsafe_prob, 6),
                "message": "Prediction available",
            })
            return base_response

        # Multiple valid predicted samples in the same month: classify unrounded monthly average.
        safe_prob = sum(float(r["Probability_Safe"]) for r in valid_rows) / valid_count
        unsafe_prob = 1.0 - safe_prob
        category = classify_district(safe_prob)
        target_counts = {}
        for r in valid_rows:
            key = "null" if r["Target"] is None else str(r["Target"])
            target_counts[key] = target_counts.get(key, 0) + 1

        base_response.update({
            "prediction_available": True,
            "result_type": "monthly_aggregate",
            "predicted_result": None,
            "water_quality_category": category,
            "target_value": None,
            "target_counts": target_counts,
            "safe_probability": round(safe_prob, 6),
            "unsafe_probability": round(unsafe_prob, 6),
            "message": "Monthly aggregate prediction available",
        })
        return base_response
    finally:
        cursor.close()
        connection.close()


def get_sample_by_id(sample_id):
    """Retrieve a single water_quality_samples record joined with district_name by Sample_ID."""
    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    try:
        query = """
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
            WHERE s.Sample_ID = %s
        """
        cursor.execute(query, (int(sample_id),))
        return cursor.fetchone()
    finally:
        cursor.close()
        connection.close()


def get_recommendation_cache(sample_id):
    """Retrieve cached recommendation metadata and JSON payload for a single Sample_ID."""
    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    try:
        query = """
            SELECT
                sample_id,
                input_fingerprint,
                original_ml_category,
                effective_recommendation_mode,
                model_version,
                standards_version,
                treatment_knowledge_version,
                utilization_knowledge_version,
                retriever_logic_version,
                shap_config_version,
                schema_version,
                prompt_version,
                gemini_model,
                recommendation_json,
                generated_at,
                updated_at
            FROM recommendation_cache
            WHERE sample_id = %s
        """
        cursor.execute(query, (int(sample_id),))
        return cursor.fetchone()
    finally:
        cursor.close()
        connection.close()


def upsert_recommendation_cache(cache_record):
    """
    Atomically insert or replace the cached recommendation row for one Sample_ID.

    Executes only as a short atomic transaction after Gemini validation succeeds,
    then returns the exact stored (generated_at, updated_at) datetimes.
    """
    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    try:
        query = """
            INSERT INTO recommendation_cache (
                sample_id,
                input_fingerprint,
                original_ml_category,
                effective_recommendation_mode,
                model_version,
                standards_version,
                treatment_knowledge_version,
                utilization_knowledge_version,
                retriever_logic_version,
                shap_config_version,
                schema_version,
                prompt_version,
                gemini_model,
                recommendation_json,
                generated_at,
                updated_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
            ON DUPLICATE KEY UPDATE
                input_fingerprint = VALUES(input_fingerprint),
                original_ml_category = VALUES(original_ml_category),
                effective_recommendation_mode = VALUES(effective_recommendation_mode),
                model_version = VALUES(model_version),
                standards_version = VALUES(standards_version),
                treatment_knowledge_version = VALUES(treatment_knowledge_version),
                utilization_knowledge_version = VALUES(utilization_knowledge_version),
                retriever_logic_version = VALUES(retriever_logic_version),
                shap_config_version = VALUES(shap_config_version),
                schema_version = VALUES(schema_version),
                prompt_version = VALUES(prompt_version),
                gemini_model = VALUES(gemini_model),
                recommendation_json = VALUES(recommendation_json),
                generated_at = CURRENT_TIMESTAMP,
                updated_at = CURRENT_TIMESTAMP
        """
        params = (
            int(cache_record["sample_id"]),
            str(cache_record["input_fingerprint"]),
            str(cache_record["original_ml_category"]),
            str(cache_record["effective_recommendation_mode"]),
            str(cache_record["model_version"]),
            str(cache_record["standards_version"]),
            str(cache_record["treatment_knowledge_version"]),
            str(cache_record["utilization_knowledge_version"]),
            str(cache_record["retriever_logic_version"]),
            str(cache_record["shap_config_version"]),
            str(cache_record["schema_version"]),
            str(cache_record["prompt_version"]),
            str(cache_record["gemini_model"]),
            str(cache_record["recommendation_json"]),
        )
        cursor.execute(query, params)
        connection.commit()

        cursor.execute(
            "SELECT generated_at, updated_at FROM recommendation_cache WHERE sample_id = %s",
            (int(cache_record["sample_id"]),),
        )
        ts_row = cursor.fetchone()
        return ts_row
    except Exception:
        connection.rollback()
        raise
    finally:
        cursor.close()
        connection.close()


_SAMPLE_FOR_UPDATE_SQL = """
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
    WHERE s.Sample_ID = %s
    FOR UPDATE
"""

_RECOMMENDATION_UPSERT_SQL = """
    INSERT INTO recommendation_cache (
        sample_id,
        input_fingerprint,
        original_ml_category,
        effective_recommendation_mode,
        model_version,
        standards_version,
        treatment_knowledge_version,
        utilization_knowledge_version,
        retriever_logic_version,
        shap_config_version,
        schema_version,
        prompt_version,
        gemini_model,
        recommendation_json,
        generated_at,
        updated_at
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
    ON DUPLICATE KEY UPDATE
        input_fingerprint = VALUES(input_fingerprint),
        original_ml_category = VALUES(original_ml_category),
        effective_recommendation_mode = VALUES(effective_recommendation_mode),
        model_version = VALUES(model_version),
        standards_version = VALUES(standards_version),
        treatment_knowledge_version = VALUES(treatment_knowledge_version),
        utilization_knowledge_version = VALUES(utilization_knowledge_version),
        retriever_logic_version = VALUES(retriever_logic_version),
        shap_config_version = VALUES(shap_config_version),
        schema_version = VALUES(schema_version),
        prompt_version = VALUES(prompt_version),
        gemini_model = VALUES(gemini_model),
        recommendation_json = VALUES(recommendation_json),
        generated_at = CURRENT_TIMESTAMP,
        updated_at = CURRENT_TIMESTAMP
"""


def atomic_verify_and_upsert_recommendation_cache(
    sample_id,
    expected_db_snapshot,
    snapshot_extractor_fn,
    cache_record,
    _before_lock_hook=None,
    connection_factory=None,
):
    """
    Atomically lock the sample row with SELECT ... FOR UPDATE, verify unchanged inputs,
    upsert recommendation_cache on the same connection/transaction, and commit once.

    Rolls back cleanly without committing if the sample vanished, changed mid-flight,
    or any SQL/JSON error occurs. Avoids any independent connection or commit inside.
    """
    if _before_lock_hook is not None:
        _before_lock_hook(int(sample_id))

    factory = connection_factory if connection_factory is not None else get_db_connection
    connection = factory()
    cursor = connection.cursor(dictionary=True)

    try:
        connection.start_transaction()
        cursor.execute(_SAMPLE_FOR_UPDATE_SQL, (int(sample_id),))
        locked_row = cursor.fetchone()

        if locked_row is None:
            connection.rollback()
            return {"committed": False, "reason": "sample_missing"}

        locked_snapshot = snapshot_extractor_fn(locked_row)
        if locked_snapshot != expected_db_snapshot:
            connection.rollback()
            return {"committed": False, "reason": "stale_input"}

        params = (
            int(cache_record["sample_id"]),
            str(cache_record["input_fingerprint"]),
            str(cache_record["original_ml_category"]),
            str(cache_record["effective_recommendation_mode"]),
            str(cache_record["model_version"]),
            str(cache_record["standards_version"]),
            str(cache_record["treatment_knowledge_version"]),
            str(cache_record["utilization_knowledge_version"]),
            str(cache_record["retriever_logic_version"]),
            str(cache_record["shap_config_version"]),
            str(cache_record["schema_version"]),
            str(cache_record["prompt_version"]),
            str(cache_record["gemini_model"]),
            str(cache_record["recommendation_json"]),
        )
        cursor.execute(_RECOMMENDATION_UPSERT_SQL, params)
        cursor.execute(
            "SELECT generated_at, updated_at FROM recommendation_cache WHERE sample_id = %s",
            (int(sample_id),),
        )
        ts_row = cursor.fetchone()
        connection.commit()
        return {
            "committed": True,
            "generated_at": ts_row["generated_at"] if ts_row else None,
            "updated_at": ts_row["updated_at"] if ts_row else None,
        }
    except Exception:
        try:
            connection.rollback()
        except Exception:
            pass
        raise
    finally:
        cursor.close()
        connection.close()
