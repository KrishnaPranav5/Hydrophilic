from pathlib import Path
from typing import Optional
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from backend.database import (
    PARAMETER_DISPLAY_NAMES,
    get_all_districts,
    get_available_months,
    get_district_summary,
    get_district_water_bodies,
    get_historical_samples,
    get_historical_summary,
    get_map_summary,
    get_monthly_prediction,
)
from backend.graphs import GENERATED_REPORTS_DIR, ensure_reports_dir
from backend.recommendation_manager import (
    InvalidSampleStateError,
    get_cached_recommendation_status,
    get_or_generate_recommendation,
)
from backend.report_manager import get_or_create_all_reports, get_or_create_report
from ml.diagnosis_engine import SUPPORTED_INTENDED_USES
from ml.prediction_service import (
    predict_district_samples,
    predict_water_body_samples,
)

# Build the paths relative to this file.
BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

# Ensure generated_reports exists before mounting it as a static route.
ensure_reports_dir()

# Create the FastAPI application instance.
app = FastAPI(title="Water Quality Monitoring and Analysis System")


@app.middleware("http")
async def prevent_stale_frontend_cache(request, call_next):
    """Prevent browsers from caching HTML/JS/CSS frontend bundles across updates."""
    response = await call_next(request)
    path = request.url.path.lower()
    if path == "/" or path.endswith((".html", ".js", ".css")):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


class ReportsRequest(BaseModel):
    district_id: int
    water_body_name: str
    source: str


class ParameterReportRequest(BaseModel):
    district_id: int
    water_body_name: str
    source: str
    parameter: str


class RecommendationRequest(BaseModel):
    intended_use: str = "drinking_water"


def validate_district_id(district_id: int):
    """Ensure district_id is a positive integer."""
    if district_id <= 0:
        raise HTTPException(
            status_code=400,
            detail="district_id must be a positive integer.",
        )


def validate_sample_id(sample_id: int):
    """Ensure sample_id is a positive integer."""
    if sample_id <= 0:
        raise HTTPException(
            status_code=400,
            detail="sample_id must be a positive integer.",
        )


def validate_intended_use(intended_use: Optional[str]):
    """Validate optional intended-use profile string cleanly."""
    cleaned = (intended_use or "drinking_water").strip()
    if cleaned not in SUPPORTED_INTENDED_USES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported intended_use profile: {cleaned!r}.",
        )
    return cleaned


def validate_location_params(water_body_name: str, source: str):
    """Ensure water_body_name and source are non-empty strings."""
    cleaned_name = water_body_name.strip()
    cleaned_source = source.strip()
    if not cleaned_name or not cleaned_source:
        raise HTTPException(
            status_code=400,
            detail="water_body_name and source are required.",
        )
    return cleaned_name, cleaned_source


@app.get("/api/health")
def health_check():
    """Simple test endpoint to confirm the FastAPI backend is running."""
    return {"status": "ok", "message": "FastAPI backend is running"}


@app.get("/api/districts")
def read_districts():
    """Return all Telangana districts ordered alphabetically."""
    try:
        districts = get_all_districts()
        return {"districts": districts}
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve districts from the database.",
        ) from error


@app.get("/api/map/summary")
def read_map_summary():
    """Return latest-recorded-month prediction summaries and classifications for all 33 districts."""
    try:
        summaries = get_map_summary()
        return {"districts": summaries}
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve map classification summary from the database.",
        ) from error


@app.get("/api/districts/{district_id}/summary")
def read_district_summary(district_id: int):
    """Return detailed latest-recorded-month water quality assessment for a single district."""
    validate_district_id(district_id)
    try:
        summary = get_district_summary(district_id)
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve district summary from the database.",
        ) from error

    if summary is None:
        raise HTTPException(status_code=404, detail="District not found.")
    return summary


@app.post("/api/districts/{district_id}/predict")
def predict_for_district(district_id: int):
    """Run scoped on-demand predictions for clean pending district samples and return updated summary."""
    validate_district_id(district_id)
    try:
        prediction_result = predict_district_samples(district_id)
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Failed to process on-demand predictions for this district.",
        ) from error

    if prediction_result.get("error") == "district_not_found":
        raise HTTPException(status_code=404, detail="District not found.")

    try:
        summary = get_district_summary(district_id)
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve updated district summary from the database.",
        ) from error

    if summary is None:
        raise HTTPException(status_code=404, detail="District not found.")

    summary["prediction_execution"] = {
        "model_executed": prediction_result["model_executed"],
        "newly_predicted_count": prediction_result["newly_predicted_count"],
        "reconciled_count": prediction_result["reconciled_count"],
        "skipped_concurrent_count": prediction_result["skipped_concurrent_count"],
        "reused_complete_count": prediction_result["reused_complete_count"],
        "complete_prediction_count": prediction_result["complete_prediction_count"],
        "incomplete_count": prediction_result["incomplete_count"],
        "inconsistent_count": prediction_result["inconsistent_count"],
        "diagnostics": prediction_result["diagnostics"],
    }
    return summary


@app.get("/api/districts/{district_id}/water-bodies")
def read_district_water_bodies(district_id: int):
    """Return distinct Water_Body_Name and Source locations for a district."""
    validate_district_id(district_id)
    try:
        result = get_district_water_bodies(district_id)
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve water bodies from the database.",
        ) from error

    if result is None:
        raise HTTPException(status_code=404, detail="District not found.")
    return result


@app.get("/api/districts/{district_id}/available-months")
def read_available_months(
    district_id: int,
    water_body_name: str = Query(..., min_length=1),
    source: str = Query(..., min_length=1),
    year: Optional[int] = Query(default=None),
):
    """Return available sampling years and chronological months for a water body."""
    validate_district_id(district_id)
    cleaned_name, cleaned_source = validate_location_params(water_body_name, source)

    if year is not None and (year < 1900 or year > 2100):
        raise HTTPException(status_code=400, detail="Invalid year value.")

    try:
        result = get_available_months(district_id, cleaned_name, cleaned_source, year)
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve available months from the database.",
        ) from error

    if result.get("error") == "district_not_found":
        raise HTTPException(status_code=404, detail="District not found.")
    if result.get("error") == "location_not_found":
        raise HTTPException(
            status_code=404,
            detail="Sampling location not found in this district.",
        )
    if result.get("error") == "year_not_found":
        raise HTTPException(
            status_code=404,
            detail="No sampling data found for the selected year.",
        )

    return result


@app.get("/api/districts/{district_id}/monthly-prediction")
def read_monthly_prediction(
    district_id: int,
    water_body_name: str = Query(..., min_length=1),
    source: str = Query(..., min_length=1),
    year: int = Query(...),
    month: int = Query(...),
):
    """Return monthly sample counts and stored prediction details for a selected month."""
    validate_district_id(district_id)
    cleaned_name, cleaned_source = validate_location_params(water_body_name, source)

    if year < 1900 or year > 2100:
        raise HTTPException(status_code=400, detail="Invalid year value.")
    if month < 1 or month > 12:
        raise HTTPException(status_code=400, detail="Month must be between 1 and 12.")

    try:
        result = get_monthly_prediction(
            district_id, cleaned_name, cleaned_source, year, month
        )
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve monthly prediction from the database.",
        ) from error

    if result.get("error") == "district_not_found":
        raise HTTPException(status_code=404, detail="District not found.")
    if result.get("error") == "records_not_found":
        raise HTTPException(
            status_code=404,
            detail="No recorded samples found for the selected location, year, and month.",
        )

    return result


@app.get("/api/districts/{district_id}/historical-summary")
def read_historical_summary(
    district_id: int,
    water_body_name: str = Query(..., min_length=1),
    source: str = Query(..., min_length=1),
):
    """Return historical sample counts and date range for a selected water body."""
    validate_district_id(district_id)
    cleaned_name, cleaned_source = validate_location_params(water_body_name, source)

    try:
        result = get_historical_summary(district_id, cleaned_name, cleaned_source)
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve historical summary from the database.",
        ) from error

    if result.get("error") == "district_not_found":
        raise HTTPException(status_code=404, detail="District not found.")
    if result.get("error") == "location_not_found":
        raise HTTPException(
            status_code=404,
            detail="Sampling location not found in this district.",
        )

    return result


@app.post("/api/historical/reports")
def create_historical_reports(payload: ReportsRequest):
    """Run scoped on-demand predictions for one water body, store in MySQL, and generate/reuse all 4 graphs."""
    validate_district_id(payload.district_id)
    cleaned_name, cleaned_source = validate_location_params(
        payload.water_body_name, payload.source
    )

    try:
        prediction_result = predict_water_body_samples(
            payload.district_id, cleaned_name, cleaned_source
        )
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Failed to process on-demand water body predictions.",
        ) from error

    if prediction_result.get("error") == "district_not_found":
        raise HTTPException(status_code=404, detail="District not found.")
    if prediction_result.get("error") == "location_not_found":
        raise HTTPException(
            status_code=404,
            detail="Sampling location not found in this district.",
        )

    samples = prediction_result["samples"]

    try:
        summary = get_historical_summary(
            payload.district_id, cleaned_name, cleaned_source
        )
        graphs = get_or_create_all_reports(
            samples,
            payload.district_id,
            cleaned_name,
            cleaned_source,
            parameter_name="pH",
        )
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Failed to generate historical graph images.",
        ) from error

    return {
        "district_id": prediction_result["district_id"],
        "district_name": prediction_result["district_name"],
        "water_body_name": cleaned_name,
        "source": cleaned_source,
        "total_samples": len(samples),
        "summary": summary,
        "prediction_execution": {
            "model_executed": prediction_result["model_executed"],
            "newly_predicted_count": prediction_result["newly_predicted_count"],
            "reconciled_count": prediction_result["reconciled_count"],
            "skipped_concurrent_count": prediction_result["skipped_concurrent_count"],
            "reused_complete_count": prediction_result["reused_complete_count"],
            "complete_prediction_count": prediction_result["complete_prediction_count"],
            "incomplete_count": prediction_result["incomplete_count"],
            "inconsistent_count": prediction_result["inconsistent_count"],
            "diagnostics": prediction_result["diagnostics"],
        },
        "default_parameter": "pH",
        "graphs": graphs,
    }


@app.post("/api/historical/parameter")
def create_parameter_report(payload: ParameterReportRequest):
    """Generate only the selected Water Quality Parameter Trend graph."""
    validate_district_id(payload.district_id)
    cleaned_name, cleaned_source = validate_location_params(
        payload.water_body_name, payload.source
    )
    cleaned_parameter = payload.parameter.strip()

    if cleaned_parameter not in PARAMETER_DISPLAY_NAMES:
        raise HTTPException(
            status_code=400,
            detail="Invalid water quality parameter selected.",
        )

    try:
        sample_result = get_historical_samples(
            payload.district_id, cleaned_name, cleaned_source
        )
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve historical samples from the database.",
        ) from error

    if sample_result.get("error") == "district_not_found":
        raise HTTPException(status_code=404, detail="District not found.")
    if sample_result.get("error") == "location_not_found":
        raise HTTPException(
            status_code=404,
            detail="Sampling location not found in this district.",
        )

    try:
        param_graph = get_or_create_report(
            sample_result["samples"],
            payload.district_id,
            cleaned_name,
            cleaned_source,
            graph_type="parameter_trend",
            parameter_name=cleaned_parameter,
        )
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Failed to generate parameter trend graph.",
        ) from error

    return {
        "district_id": sample_result["district_id"],
        "water_body_name": cleaned_name,
        "source": cleaned_source,
        "parameter": param_graph["parameter"],
        "display_name": param_graph["display_name"],
        "available": param_graph["available"],
        "cache_hit": param_graph["cache_hit"],
        "image_url": param_graph["image_url"],
        "message": param_graph["message"],
    }


_UPSTREAM_INVALID_CODES = frozenset({
    "invalid_json_or_schema",
    "unsupported_recommendation_rejected",
    "empty_response",
    "safety_blocked_response",
})


@app.get("/api/samples/{sample_id}/recommendations")
async def read_sample_recommendations(
    sample_id: int,
    intended_use: Optional[str] = Query(default="drinking_water"),
):
    """
    Strictly read-only recommendation cache lookup for one Sample_ID.

    Never invokes Gemini, never triggers ML inference, and never mutates the cache.
    """
    validate_sample_id(sample_id)
    cleaned_use = validate_intended_use(intended_use)

    try:
        result = await run_in_threadpool(
            get_cached_recommendation_status,
            sample_id,
            intended_use=cleaned_use,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve cached recommendations from the database.",
        ) from error

    if result.get("status") == "sample_not_found":
        raise HTTPException(status_code=404, detail="Water quality sample not found.")
    if result.get("status") == "invalid_sample_state":
        raise HTTPException(
            status_code=422,
            detail=result.get("message") or "Sample record has invalid data.",
        )
    if result.get("status") == "resource_version_mismatch":
        return JSONResponse(status_code=503, content=result)

    return result


@app.post("/api/samples/{sample_id}/recommendations")
async def create_or_reuse_sample_recommendations(
    sample_id: int,
    payload: Optional[RecommendationRequest] = None,
    intended_use: Optional[str] = Query(default=None),
):
    """
    Explicitly request water utilization/treatment recommendations for one Sample_ID.

    Reuses validated cache immediately on hit; calls Gemini only on cache miss/stale,
    or returns deterministic fallback payload on Gemini unavailability.
    """
    validate_sample_id(sample_id)
    requested_use = (
        intended_use
        if intended_use is not None
        else (payload.intended_use if payload is not None else "drinking_water")
    )
    cleaned_use = validate_intended_use(requested_use)

    try:
        result = await run_in_threadpool(
            get_or_generate_recommendation,
            sample_id,
            intended_use=cleaned_use,
        )
    except InvalidSampleStateError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Failed to process recommendation request.",
        ) from error

    status_val = result.get("status")
    if status_val == "sample_not_found":
        raise HTTPException(status_code=404, detail="Water quality sample not found.")
    if status_val == "invalid_sample_state":
        raise HTTPException(
            status_code=422,
            detail=result.get("message") or "Sample record has invalid data.",
        )
    if status_val == "stale_input":
        return JSONResponse(status_code=409, content=result)
    if status_val == "resource_version_mismatch":
        return JSONResponse(status_code=503, content=result)
    if status_val == "recommendation_unavailable":
        err_code = result.get("error_code")
        http_status = 502 if err_code in _UPSTREAM_INVALID_CODES else 503
        return JSONResponse(status_code=http_status, content=result)

    return result


# Mount generated report PNGs BEFORE the root frontend mount.
app.mount(
    "/generated_reports",
    StaticFiles(directory=GENERATED_REPORTS_DIR),
    name="generated_reports",
)

# Mount the frontend directory at "/" AFTER all API routes and /generated_reports.
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
