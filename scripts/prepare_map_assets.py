"""
Generate Stage 4 Telangana district PNG images and positioning metadata.

Reads the verified 33-district GeoJSON file in data/telangana_districts.geojson,
matches each feature against the MySQL `districts` table, projects coordinates
preserving the geographical aspect ratio, generates 33 transparent PNG images
inside frontend/images/districts/<district_id>.png using Matplotlib (Agg), and
writes frontend/images/districts/districts_metadata.json.
"""

import json
import math
from pathlib import Path
import sys

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
import numpy as np

# Allow importing backend.database when running this script directly.
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from backend.database import get_all_districts  # noqa: E402

DATA_DIR = BASE_DIR / "data"
GEOJSON_PATH = DATA_DIR / "telangana_districts.geojson"
SOURCE_META_PATH = DATA_DIR / "SOURCE_METADATA.json"
DISTRICTS_IMG_DIR = BASE_DIR / "frontend" / "images" / "districts"
OUTPUT_META_PATH = DISTRICTS_IMG_DIR / "districts_metadata.json"

# Mapping for the 7 naming/spelling differences between the 2019-era GeoJSON
# (`dtname`) and the current MySQL `districts` table (`district_name`).
GEOJSON_TO_DB_NAME = {
    "Warangal Urban": "Hanumakonda",
    "Warangal Rural": "Warangal",
    "Jayashankar": "Jayashankar Bhupalpally",
    "Jagitial": "Jagtial",
    "Jangoan": "Jangaon",
    "Medchal Malkajgiri": "Medchal-Malkajgiri",
    "Ranga Reddy": "Rangareddy",
}

# Reference canvas layout constants (pixels).
INNER_WIDTH = 1100.0
OUTER_MARGIN = 50.0
PNG_STROKE_PAD = 3


def perpendicular_distance(point, start, end):
    """Return perpendicular distance from `point` to segment (`start`, `end`)."""
    sx, sy = start
    ex, ey = end
    px, py = point
    dx = ex - sx
    dy = ey - sy
    if dx == 0.0 and dy == 0.0:
        return math.hypot(px - sx, py - sy)
    numerator = abs(dy * px - dx * py + ex * sy - ey * sx)
    denominator = math.hypot(dx, dy)
    return numerator / denominator


def douglas_peucker(points, epsilon):
    """Simplify a sequence of (x, y) points using the Douglas-Peucker algorithm."""
    if len(points) <= 2:
        return list(points)

    max_dist = -1.0
    split_index = 0
    for i in range(1, len(points) - 1):
        dist = perpendicular_distance(points[i], points[0], points[-1])
        if dist > max_dist:
            max_dist = dist
            split_index = i

    if max_dist > epsilon:
        left = douglas_peucker(points[: split_index + 1], epsilon)
        right = douglas_peucker(points[split_index:], epsilon)
        return left[:-1] + right

    return [points[0], points[-1]]


def simplify_ring(ring_points, epsilon):
    """Simplify a closed polygon ring while keeping at least 4 valid vertices."""
    if len(ring_points) <= 4:
        return [[round(x, 1), round(y, 1)] for x, y in ring_points]

    # Drop duplicate closing vertex before simplifying an open chain, then re-close.
    open_pts = ring_points[:-1] if ring_points[0] == ring_points[-1] else list(ring_points)
    mid = len(open_pts) // 2
    part_a = douglas_peucker(open_pts[: mid + 1], epsilon)
    part_b = douglas_peucker(open_pts[mid:] + [open_pts[0]], epsilon)
    simplified = part_a[:-1] + part_b[:-1]

    # Fall back to tighter epsilon if too few vertices remain.
    if len(simplified) < 8 and epsilon > 0.15:
        return simplify_ring(ring_points, epsilon / 2.0)

    return [[round(x, 1), round(y, 1)] for x, y in simplified]


def remove_legacy_variant_dirs():
    """Remove the four empty legacy colour-variant subdirectories if empty."""
    for folder_name in ("neutral", "safe", "moderate", "critical"):
        folder_path = DISTRICTS_IMG_DIR / folder_name
        if folder_path.exists() and folder_path.is_dir():
            contents = list(folder_path.iterdir())
            if contents:
                raise RuntimeError(f"Expected empty directory, found files in {folder_path}")
            folder_path.rmdir()
            print(f"Removed empty legacy directory: {folder_path}")


def main():
    if not GEOJSON_PATH.exists():
        raise FileNotFoundError(f"Missing GeoJSON file: {GEOJSON_PATH}")

    DISTRICTS_IMG_DIR.mkdir(parents=True, exist_ok=True)
    remove_legacy_variant_dirs()

    # 1. Load districts from MySQL.
    db_districts = get_all_districts()
    db_by_name = {row["district_name"]: row["district_id"] for row in db_districts}
    print(f"Loaded {len(db_by_name)} districts from MySQL.")

    # 2. Load GeoJSON features and compute global bounding box.
    geojson = json.loads(GEOJSON_PATH.read_text(encoding="utf-8"))
    features = geojson["features"]
    if len(features) != 33:
        raise ValueError(f"Expected 33 GeoJSON features, found {len(features)}")

    min_lon = min_lat = float("inf")
    max_lon = max_lat = float("-inf")
    for feature in features:
        geom = feature["geometry"]
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        for poly in polys:
            for lon, lat in poly[0]:
                min_lon = min(min_lon, lon)
                max_lon = max(max_lon, lon)
                min_lat = min(min_lat, lat)
                max_lat = max(max_lat, lat)

    # 3. Calculate aspect-ratio-preserving equirectangular projection.
    mid_lat = (min_lat + max_lat) / 2.0
    cos_lat = math.cos(math.radians(mid_lat))
    proj_lon_span = (max_lon - min_lon) * cos_lat
    proj_lat_span = max_lat - min_lat
    scale = INNER_WIDTH / proj_lon_span
    inner_height = proj_lat_span * scale

    ref_width = int(round(INNER_WIDTH + 2.0 * OUTER_MARGIN))
    ref_height = int(round(inner_height + 2.0 * OUTER_MARGIN))
    print(f"Reference canvas: {ref_width} x {ref_height} px (aspect={ref_width / ref_height:.4f})")

    def project(lon, lat):
        x = OUTER_MARGIN + (lon - min_lon) * cos_lat * scale
        y = OUTER_MARGIN + (max_lat - lat) * scale
        return (x, y)

    # 4. Match every GeoJSON district to MySQL, generate PNG, and collect metadata.
    district_entries = []
    matched_ids = set()

    for feature in features:
        props = feature["properties"]
        geo_name = props["dtname"]
        db_name = GEOJSON_TO_DB_NAME.get(geo_name, geo_name)
        if db_name not in db_by_name:
            raise KeyError(f"GeoJSON district '{geo_name}' (-> '{db_name}') not found in MySQL")

        district_id = db_by_name[db_name]
        if district_id in matched_ids:
            raise ValueError(f"Duplicate match for district_id={district_id} ({db_name})")
        matched_ids.add(district_id)

        geom = feature["geometry"]
        raw_polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]

        projected_polys = []
        all_xs = []
        all_ys = []
        for poly in raw_polys:
            outer_ring = [project(lon, lat) for lon, lat in poly[0]]
            projected_polys.append(outer_ring)
            for x, y in outer_ring:
                all_xs.append(x)
                all_ys.append(y)

        # Cropped integer pixel bounding box with small stroke padding.
        x0 = max(0, int(math.floor(min(all_xs))) - PNG_STROKE_PAD)
        y0 = max(0, int(math.floor(min(all_ys))) - PNG_STROKE_PAD)
        x1 = min(ref_width, int(math.ceil(max(all_xs))) + PNG_STROKE_PAD)
        y1 = min(ref_height, int(math.ceil(max(all_ys))) + PNG_STROKE_PAD)
        box_w = x1 - x0
        box_h = y1 - y0

        # Render transparent PNG using Matplotlib Agg at exact 1:1 pixel resolution.
        dpi = 100
        fig = Figure(figsize=(box_w / dpi, box_h / dpi), dpi=dpi)
        fig.patch.set_alpha(0.0)
        FigureCanvasAgg(fig)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.patch.set_alpha(0.0)
        ax.set_xlim(x0, x0 + box_w)
        ax.set_ylim(y0 + box_h, y0)
        ax.axis("off")

        for ring in projected_polys:
            verts = np.asarray(ring, dtype=float)
            codes = np.full(len(verts), MplPath.LINETO, dtype=np.uint8)
            codes[0] = MplPath.MOVETO
            codes[-1] = MplPath.CLOSEPOLY
            patch = PathPatch(
                MplPath(verts, codes),
                facecolor="#e2e8f0",
                edgecolor="#334155",
                linewidth=1.5,
                joinstyle="round",
                antialiased=True,
            )
            ax.add_patch(patch)

        img_filename = f"{district_id}.png"
        img_path = DISTRICTS_IMG_DIR / img_filename
        fig.savefig(img_path, format="png", dpi=dpi, transparent=True)

        # Simplify polygons for lightweight HTML <area coords> while preserving small districts.
        epsilon = 0.25 if db_name == "Hyderabad" else 0.55
        simplified_polys = [simplify_ring(ring, epsilon) for ring in projected_polys]

        district_entries.append({
            "district_id": district_id,
            "district_name": db_name,
            "geojson_name": geo_name,
            "dist_lgd": props.get("Dist_LGD"),
            "image_path": f"images/districts/{img_filename}",
            "x": x0,
            "y": y0,
            "width": box_w,
            "height": box_h,
            "area_px": round(box_w * box_h, 1),
            "polygons": simplified_polys,
        })

    if len(matched_ids) != 33:
        raise ValueError(f"Expected 33 matched districts, got {len(matched_ids)}")

    # Sort metadata by district_id for clean reproducibility.
    district_entries.sort(key=lambda d: d["district_id"])

    source_meta = {}
    if SOURCE_META_PATH.exists():
        source_meta = json.loads(SOURCE_META_PATH.read_text(encoding="utf-8"))

    output_payload = {
        "source": source_meta,
        "projection": {
            "type": "equirectangular_cos_mid_lat",
            "mid_lat_deg": round(mid_lat, 6),
            "cos_mid_lat": round(cos_lat, 6),
            "reference_width": ref_width,
            "reference_height": ref_height,
            "outer_margin_px": OUTER_MARGIN,
        },
        "district_count": len(district_entries),
        "districts": district_entries,
    }
    OUTPUT_META_PATH.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")

    total_vertices = sum(len(poly) for d in district_entries for poly in d["polygons"])
    print(f"Generated 33 PNGs in {DISTRICTS_IMG_DIR}")
    print(f"Saved metadata to {OUTPUT_META_PATH} (total simplified vertices: {total_vertices})")


if __name__ == "__main__":
    main()
