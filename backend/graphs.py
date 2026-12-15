"""
Matplotlib graph generation functions for Stages 7 & 8 (Historical Trend Analysis).

Configures the non-interactive Agg backend so PNG graphs can be generated safely
on the server without opening desktop GUI windows.
"""

from datetime import date, datetime
import hashlib
import math
import os
from pathlib import Path
import threading
import uuid

import matplotlib

# Must be called before importing matplotlib.pyplot.
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from backend.database import (  # noqa: E402
    CLASS_MAPPING_VERIFIED,
    PARAMETER_DISPLAY_NAMES,
    SAFE_LABEL,
    UNSAFE_LABEL,
    classify_prediction_record,
    is_complete_prediction_record,
    is_valid_probability,
)

BASE_DIR = Path(__file__).resolve().parent.parent
GENERATED_REPORTS_DIR = BASE_DIR / "generated_reports"

# Synchronize Matplotlib plotting calls across concurrent requests.
PLOT_LOCK = threading.Lock()

FIGURE_SIZE = (7.0, 4.0)
FIGURE_DPI = 130


def ensure_reports_dir():
    """Ensure the local generated_reports directory exists."""
    GENERATED_REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def build_safe_filename(
    district_id,
    water_body_name,
    source,
    graph_type,
    parameter_name="",
    data_hash="",
):
    """Build a collision-free PNG filename without using raw user text in the path."""
    location_key = f"{int(district_id)}|{water_body_name}|{source}"
    location_hash = hashlib.sha256(location_key.encode("utf-8")).hexdigest()[:12]
    param_part = f"_{parameter_name.lower()}" if parameter_name else ""
    version_tag = data_hash[:16] if data_hash else uuid.uuid4().hex[:8]
    return f"d{int(district_id)}_{location_hash}_{graph_type}{param_part}_{version_tag}.png"


def save_figure_atomically(fig, output_path):
    """Write figure to a temporary PNG file first, then atomically replace output_path."""
    tmp_path = output_path.with_name(f"{output_path.stem}.{uuid.uuid4().hex[:8]}.tmp.png")
    try:
        fig.savefig(tmp_path, format="png", dpi=FIGURE_DPI, facecolor="#ffffff")
        os.replace(tmp_path, output_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def to_python_date(value):
    """Convert MySQL date/datetime/ISO string to a Python date object."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def is_valid_number(value):
    """Return True if value is a finite real number."""
    if value is None:
        return False
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return False
    return not (math.isnan(numeric) or math.isinf(numeric))


def get_parameter_y_label(parameter):
    """Return an accurate Y-axis label without inventing unverified measurement units."""
    display_name = PARAMETER_DISPLAY_NAMES[parameter]
    if parameter == "Color":
        return "Color (Encoded Value)"
    if parameter == "Odor":
        return "Odor (Recorded Value)"
    return display_name


def format_date_axis(ax, dates):
    """Format the horizontal date axis clearly with year-month-day labels."""
    if len(dates) == 1:
        ax.set_xticks(dates)
    else:
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    for label in ax.get_xticklabels():
        label.set_rotation(22)
        label.set_horizontalalignment("right")


def apply_common_axis_style(ax, title_text, y_label):
    """Apply consistent minimalistic light-theme styling to a Matplotlib axes."""
    ax.set_facecolor("#ffffff")
    ax.set_title(title_text, fontsize=11, fontweight="bold", color="#1e293b", pad=10)
    ax.set_xlabel("Sample Date", fontsize=9.5, color="#334155")
    ax.set_ylabel(y_label, fontsize=9.5, color="#334155")
    ax.tick_params(axis="both", labelsize=8.5, colors="#475569")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def generate_probability_trend(samples, district_id, water_body_name, source, data_hash=""):
    """Generate Graph 1: Safe and Unsafe Probability Trend line chart."""
    if not samples:
        return {
            "available": False,
            "image_path": None,
            "image_url": None,
            "message": "Prediction data not available",
        }

    dates = []
    safe_series = []
    unsafe_series = []
    valid_count = 0

    for row in samples:
        dates.append(to_python_date(row["Sample_Date"]))
        if is_complete_prediction_record(row):
            safe_prob = float(row["Probability_Safe"])
            safe_series.append(safe_prob * 100.0)
            unsafe_series.append((1.0 - safe_prob) * 100.0)
            valid_count += 1
        else:
            safe_series.append(np.nan)
            unsafe_series.append(np.nan)

    if valid_count == 0:
        return {
            "available": False,
            "image_path": None,
            "image_url": None,
            "message": "Prediction data not available",
        }

    ensure_reports_dir()
    filename = build_safe_filename(
        district_id,
        water_body_name,
        source,
        "probability_trend",
        data_hash=data_hash,
    )
    output_path = GENERATED_REPORTS_DIR / filename

    with PLOT_LOCK:
        fig = None
        try:
            fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI, facecolor="#ffffff")
            ax.plot(
                dates,
                safe_series,
                color="#16a34a",
                marker="o",
                linewidth=2.0,
                markersize=5.5,
                label="Safe Probability (%)",
            )
            ax.plot(
                dates,
                unsafe_series,
                color="#dc2626",
                marker="s",
                linewidth=2.0,
                markersize=5.5,
                label="Unsafe Probability (%)",
            )
            ax.set_ylim(-3, 105)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            apply_common_axis_style(
                ax,
                "Safe and Unsafe Probability Trend",
                "Prediction Probability (%)",
            )
            format_date_axis(ax, dates)
            ax.legend(loc="best", fontsize=8.5, frameon=True)
            fig.tight_layout()
            save_figure_atomically(fig, output_path)
        finally:
            if fig is not None:
                plt.close(fig)

    return {
        "available": True,
        "image_path": f"generated_reports/{filename}",
        "image_url": f"/generated_reports/{filename}",
        "message": None,
    }


def generate_parameter_trend(
    samples,
    parameter,
    district_id,
    water_body_name,
    source,
    graph_type="parameter_trend",
    data_hash="",
):
    """Generate Graph 2 (or Graph 4 for Turbidity): Water Quality Parameter Trend line chart."""
    if parameter not in PARAMETER_DISPLAY_NAMES:
        raise ValueError(f"Unsupported parameter: {parameter}")

    display_name = PARAMETER_DISPLAY_NAMES[parameter]
    if not samples:
        return {
            "available": False,
            "parameter": parameter,
            "display_name": display_name,
            "image_path": None,
            "image_url": None,
            "message": f"No {display_name} measurements available",
        }

    dates = []
    values = []
    valid_count = 0

    for row in samples:
        dates.append(to_python_date(row["Sample_Date"]))
        raw_value = row.get(parameter)
        if is_valid_number(raw_value):
            values.append(float(raw_value))
            valid_count += 1
        else:
            values.append(np.nan)

    if valid_count == 0:
        return {
            "available": False,
            "parameter": parameter,
            "display_name": display_name,
            "image_path": None,
            "image_url": None,
            "message": f"No {display_name} measurements available",
        }

    ensure_reports_dir()
    filename = build_safe_filename(
        district_id,
        water_body_name,
        source,
        graph_type,
        parameter_name=parameter if graph_type == "parameter_trend" else "",
        data_hash=data_hash,
    )
    output_path = GENERATED_REPORTS_DIR / filename

    with PLOT_LOCK:
        fig = None
        try:
            fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI, facecolor="#ffffff")
            ax.plot(
                dates,
                values,
                color="#2563eb",
                marker="o",
                linewidth=2.0,
                markersize=5.5,
                label=display_name,
            )
            ax.margins(y=0.14)
            apply_common_axis_style(
                ax,
                f"{display_name} Trend",
                get_parameter_y_label(parameter),
            )
            format_date_axis(ax, dates)
            fig.tight_layout()
            save_figure_atomically(fig, output_path)
        finally:
            if fig is not None:
                plt.close(fig)

    return {
        "available": True,
        "parameter": parameter,
        "display_name": display_name,
        "image_path": f"generated_reports/{filename}",
        "image_url": f"/generated_reports/{filename}",
        "message": None,
    }


def generate_prediction_distribution(
    samples,
    district_id,
    water_body_name,
    source,
    class_mapping_verified=CLASS_MAPPING_VERIFIED,
    safe_label_value=SAFE_LABEL,
    data_hash="",
):
    """Generate Graph 3: Safe and Unsafe Prediction Distribution doughnut chart."""
    if not samples:
        return {
            "available": False,
            "image_path": None,
            "image_url": None,
            "message": "No predicted samples",
        }

    complete_rows = []
    incomplete_rows = []
    for row in samples:
        diag = classify_prediction_record(row)
        if diag["state"] == "complete":
            complete_rows.append(row)
        elif diag["state"] == "incomplete_target_only":
            incomplete_rows.append(row)

    usable_rows = complete_rows + incomplete_rows
    if not usable_rows:
        return {
            "available": False,
            "image_path": None,
            "image_url": None,
            "message": "No predicted samples",
        }

    if not class_mapping_verified or safe_label_value is None:
        return {
            "available": False,
            "image_path": None,
            "image_url": None,
            "message": "Prediction class mapping not verified",
        }

    safe_count = sum(1 for row in usable_rows if int(row["Target"]) == safe_label_value)
    unsafe_count = sum(1 for row in usable_rows if int(row["Target"]) == UNSAFE_LABEL)
    incomplete_count = len(incomplete_rows)
    total_classified = len(usable_rows)

    safe_pct = (safe_count / total_classified) * 100.0
    unsafe_pct = (unsafe_count / total_classified) * 100.0

    sizes = []
    colors = []
    if safe_count > 0:
        sizes.append(safe_count)
        colors.append("#22c55e")
    if unsafe_count > 0:
        sizes.append(unsafe_count)
        colors.append("#ef4444")

    ensure_reports_dir()
    filename = build_safe_filename(
        district_id,
        water_body_name,
        source,
        "prediction_distribution",
        data_hash=data_hash,
    )
    output_path = GENERATED_REPORTS_DIR / filename

    with PLOT_LOCK:
        fig = None
        try:
            fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI, facecolor="#ffffff")
            ax.pie(
                sizes,
                colors=colors,
                startangle=90,
                wedgeprops={"width": 0.42, "edgecolor": "#ffffff", "linewidth": 2},
            )
            ax.text(
                0,
                0,
                f"Classified\n{total_classified} / {len(samples)}",
                ha="center",
                va="center",
                fontsize=9.5,
                fontweight="bold",
                color="#1e293b",
            )
            handles = [
                Patch(facecolor="#22c55e", label=f"Safe: {safe_count} ({safe_pct:.1f}%)"),
                Patch(facecolor="#ef4444", label=f"Unsafe: {unsafe_count} ({unsafe_pct:.1f}%)"),
            ]
            if incomplete_count > 0:
                handles.append(
                    Patch(
                        facecolor="#94a3b8",
                        label=f"Incomplete (Target only): {incomplete_count}",
                    )
                )
            ax.legend(
                handles=handles,
                loc="center left",
                bbox_to_anchor=(0.95, 0.5),
                fontsize=9,
                frameon=False,
            )
            ax.set_title(
                "Safe and Unsafe Prediction Distribution",
                fontsize=11,
                fontweight="bold",
                color="#1e293b",
                pad=10,
            )
            ax.axis("equal")
            fig.tight_layout()
            save_figure_atomically(fig, output_path)
        finally:
            if fig is not None:
                plt.close(fig)

    return {
        "available": True,
        "safe_count": safe_count,
        "unsafe_count": unsafe_count,
        "classified_samples": total_classified,
        "total_samples": len(samples),
        "image_path": f"generated_reports/{filename}",
        "image_url": f"/generated_reports/{filename}",
        "message": None,
    }


def generate_turbidity_trend(samples, district_id, water_body_name, source, data_hash=""):
    """Generate Graph 4: Turbidity Trend line chart by reusing parameter plotting."""
    return generate_parameter_trend(
        samples=samples,
        parameter="Turbidity",
        district_id=district_id,
        water_body_name=water_body_name,
        source=source,
        graph_type="turbidity_trend",
        data_hash=data_hash,
    )
