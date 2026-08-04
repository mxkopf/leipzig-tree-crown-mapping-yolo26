#!/usr/bin/env python3
"""
Create Leipzig map statistics from the final district-wise tree-crown map.

This script summarises the final Leipzig tree-crown GeoPackages produced by:

  scripts/06_predict_leipzig_map.py

It creates:
- city-wide Leipzig crown summary,
- district-level crown summary,
- urban/non-forest versus forest spatial-context summary,
- crown-size histogram tables.

This script does not evaluate prediction accuracy. Accuracy evaluation is done by:
- scripts/05_evaluate_predictions.py
- scripts/07_evaluate_leipzig_map.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.ops import unary_union


EXPECTED_CRS = "EPSG:25833"
DEFAULT_CANDIDATE = "c0p16_nms0p5_ret0p7"

AREA_BIN_WIDTH = 1
AREA_BIN_MAX = 250

DISTRICT_LABELS = {
    "mitte": "Mitte",
    "nordost": "Nordost",
    "ost": "Ost",
    "suedost": "Südost",
    "sued": "Süd",
    "suedwest": "Südwest",
    "west": "West",
    "alt_west": "Alt-West",
    "nordwest": "Nordwest",
    "nord": "Nord",
}

DISTRICT_ORDER = [
    "Mitte",
    "Nordost",
    "Ost",
    "Südost",
    "Süd",
    "Südwest",
    "West",
    "Alt-West",
    "Nordwest",
    "Nord",
]


def repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


ROOT = repository_root()


def stop(message: str) -> None:
    raise SystemExit(f"STOP: {message}")


def resolve_path(value: str | Path, root: Path = ROOT) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (root / path).resolve()


def slugify(text: str) -> str:
    text = text.strip().lower()
    text = text.replace("ä", "ae")
    text = text.replace("ö", "oe")
    text = text.replace("ü", "ue")
    text = text.replace("ß", "ss")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create Leipzig tree-crown map summary statistics."
    )

    parser.add_argument(
        "--map-dir",
        default="runs/final_tuned_yolo26x_rgbi_areastratified/06_leipzig_map_predictions",
        help="Directory containing district-wise final Leipzig map GeoPackages.",
    )
    parser.add_argument(
        "--boundary",
        default="data/boundaries/leipzig_stadtbezirke/Stadtbezirke_Leipzig_UTM33N.json",
        help="Leipzig district boundary file.",
    )
    parser.add_argument(
        "--forest-mask",
        default="data/boundaries/leipzig_forest/forrest_leipzig.gpkg",
        help="ATKIS AX_Wald forest mask clipped to Leipzig.",
    )
    parser.add_argument(
        "--output-dir",
        default="runs/final_tuned_yolo26x_rgbi_areastratified/08_map_statistics",
        help="Output directory for tables and metadata.",
    )
    parser.add_argument(
        "--candidate-name",
        default=DEFAULT_CANDIDATE,
        help="Selected post-processing candidate name.",
    )
    parser.add_argument(
        "--cover-mode",
        choices=["centroid_summed", "summed_clipped", "union"],
        default="centroid_summed",
        help=(
            "Crown-cover calculation mode. The final thesis spatial-context "
            "summary used centroid_summed."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")

    return parser.parse_args()


def list_layers(path: Path) -> list[str]:
    try:
        import pyogrio

        layers = pyogrio.list_layers(path)
        geom_layers = []
        fallback_layers = []

        for layer in layers:
            name = str(layer[0])
            geom_type = layer[1] if len(layer) > 1 else None
            fallback_layers.append(name)
            if geom_type not in [None, "", "None"]:
                geom_layers.append(name)

        return geom_layers or fallback_layers

    except Exception:
        return []


def read_vector(path: Path) -> gpd.GeoDataFrame:
    layers = list_layers(path)

    if layers:
        gdf = gpd.read_file(path, layer=layers[0])
    else:
        gdf = gpd.read_file(path)

    if gdf.empty:
        return gpd.GeoDataFrame({"geometry": []}, geometry="geometry", crs=EXPECTED_CRS)

    if gdf.crs is None:
        gdf = gdf.set_crs(EXPECTED_CRS)
    elif gdf.crs.to_string() != EXPECTED_CRS:
        gdf = gdf.to_crs(EXPECTED_CRS)

    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = gdf[~gdf.geometry.is_empty].copy()

    try:
        gdf["geometry"] = gdf.geometry.make_valid()
    except Exception:
        gdf["geometry"] = gdf.geometry.buffer(0)

    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = gdf[~gdf.geometry.is_empty].copy()
    gdf = gdf.reset_index(drop=True)

    return gdf


def union_geometries(geoms) -> Any:
    geoms = [g for g in geoms if g is not None and not g.is_empty]

    if not geoms:
        stop("No valid geometries to union.")

    try:
        from shapely import union_all
        return union_all(geoms)
    except Exception:
        return unary_union(geoms)


def list_tree_files(map_dir: Path, candidate_name: str) -> list[Path]:
    candidate_dir = map_dir / candidate_name

    search_roots = []
    if candidate_dir.is_dir():
        search_roots.append(candidate_dir)
    if map_dir.is_dir():
        search_roots.append(map_dir)

    files = []

    for root in search_roots:
        files.extend(sorted(root.rglob("*_predictions_centroid_in_district.gpkg")))
        files.extend(sorted(root.rglob("*_predictions_centroid_in_district_fixed.gpkg")))
        files.extend(sorted(root.rglob("*_tree_crowns_centroid_fixed.gpkg")))

    unique = []
    seen = set()

    for path in files:
        key = str(path.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(path)

    return unique


def district_slug_from_tree_file(path: Path) -> str:
    name = path.name

    for suffix in [
        "_predictions_centroid_in_district.gpkg",
        "_predictions_centroid_in_district_fixed.gpkg",
        "_tree_crowns_centroid_fixed.gpkg",
    ]:
        if name.endswith(suffix):
            return name[: -len(suffix)]

    return path.stem


def read_boundaries(path: Path) -> gpd.GeoDataFrame:
    gdf = read_vector(path)

    if gdf.empty:
        stop(f"Boundary file is empty: {path}")

    if "Name" not in gdf.columns:
        stop(f"Expected boundary field 'Name'. Available columns: {list(gdf.columns)}")

    gdf["district_name"] = gdf["Name"].astype(str)
    gdf["district_slug"] = gdf["district_name"].apply(slugify)

    return gdf


def read_all_crowns(tree_files: list[Path]) -> gpd.GeoDataFrame:
    parts = []

    for path in tree_files:
        print(f"[trees] reading {path.name}")
        gdf = read_vector(path)
        slug = district_slug_from_tree_file(path)
        gdf["source_district_slug"] = slug
        gdf["source_district"] = DISTRICT_LABELS.get(slug, slug)
        parts.append(gdf)

    if not parts:
        stop("No crown GeoPackages found.")

    crowns = pd.concat(parts, ignore_index=True)
    crowns = gpd.GeoDataFrame(crowns, geometry="geometry", crs=EXPECTED_CRS)
    crowns = crowns[crowns.geometry.notna() & ~crowns.geometry.is_empty].copy()
    crowns["crown_area_m2"] = crowns.geometry.area.astype(float)
    crowns["centroid"] = crowns.geometry.centroid

    return crowns.reset_index(drop=True)


def select_by_centroid(crowns: gpd.GeoDataFrame, zone_geom) -> gpd.GeoDataFrame:
    centroids = gpd.GeoSeries(crowns["centroid"], crs=EXPECTED_CRS)

    try:
        mask = centroids.within(zone_geom)
    except Exception:
        mask = centroids.apply(lambda g: g.within(zone_geom))

    return crowns.loc[mask.to_numpy()].copy()


def cover_area(
    crowns: gpd.GeoDataFrame,
    zone_geom,
    *,
    cover_mode: str,
) -> float:
    if crowns.empty:
        return 0.0

    if cover_mode == "centroid_summed":
        return float(crowns["crown_area_m2"].sum())

    try:
        possible_idx = list(crowns.sindex.query(zone_geom, predicate="intersects"))
        sub = crowns.iloc[possible_idx].copy()
    except Exception:
        sub = crowns[crowns.geometry.intersects(zone_geom)].copy()

    if sub.empty:
        return 0.0

    intersections = sub.geometry.intersection(zone_geom)
    intersections = [g for g in intersections if g is not None and not g.is_empty]

    if not intersections:
        return 0.0

    if cover_mode == "summed_clipped":
        return float(sum(g.area for g in intersections))

    if cover_mode == "union":
        return float(union_geometries(intersections).area)

    raise ValueError(f"Unknown cover mode: {cover_mode}")


def area_distribution(areas: np.ndarray) -> pd.DataFrame:
    areas = np.asarray(areas, dtype=float)
    areas = areas[np.isfinite(areas)]
    plotted = areas[(areas >= 0) & (areas <= AREA_BIN_MAX)]

    total = int(len(plotted))
    rows = []

    for low in range(0, AREA_BIN_MAX, AREA_BIN_WIDTH):
        high = low + AREA_BIN_WIDTH
        count = int(((plotted >= low) & (plotted < high)).sum())
        rows.append(
            {
                "area_class": f"{low}-{high}",
                "class_min_m2": float(low),
                "class_max_m2": float(high),
                "class_mid_m2": float((low + high) / 2),
                "crown_count": count,
                "share_of_crowns_pct": 100.0 * count / total if total else 0.0,
                "histogram_note": (
                    f"Histogram uses {AREA_BIN_WIDTH} m² bins from 0 to "
                    f"{AREA_BIN_MAX} m²; crowns >{AREA_BIN_MAX} m² are excluded "
                    "from the histogram only."
                ),
            }
        )

    return pd.DataFrame(rows)


def summarise_crowns(
    *,
    zone_key: str,
    zone_label: str,
    zone_description: str,
    zone_geom,
    zone_crowns: gpd.GeoDataFrame,
    cover_mode: str,
) -> dict:
    zone_area_m2 = float(zone_geom.area)
    areas = zone_crowns["crown_area_m2"].to_numpy(dtype=float)

    mapped_crowns = int(len(zone_crowns))
    summed_area_m2 = float(np.nansum(areas)) if len(areas) else 0.0
    cover_area_m2 = cover_area(zone_crowns, zone_geom, cover_mode=cover_mode)

    return {
        "zone_key": zone_key,
        "zone_label": zone_label,
        "zone_description": zone_description,
        "zone_area_m2": zone_area_m2,
        "zone_area_km2": zone_area_m2 / 1_000_000.0,
        "mapped_crowns": mapped_crowns,
        "crown_density_per_km2": mapped_crowns / (zone_area_m2 / 1_000_000.0),
        "summed_crown_area_m2": summed_area_m2,
        "summed_crown_area_ha": summed_area_m2 / 10_000.0,
        "crown_cover_area_m2": cover_area_m2,
        "crown_cover_area_ha": cover_area_m2 / 10_000.0,
        "crown_cover_pct": 100.0 * cover_area_m2 / zone_area_m2,
        "mean_crown_area_m2": float(np.nanmean(areas)) if len(areas) else np.nan,
        "median_crown_area_m2": float(np.nanmedian(areas)) if len(areas) else np.nan,
        "q25_crown_area_m2": float(np.nanpercentile(areas, 25)) if len(areas) else np.nan,
        "q75_crown_area_m2": float(np.nanpercentile(areas, 75)) if len(areas) else np.nan,
        "min_crown_area_m2": float(np.nanmin(areas)) if len(areas) else np.nan,
        "max_crown_area_m2": float(np.nanmax(areas)) if len(areas) else np.nan,
        "cover_mode": cover_mode,
    }


def make_district_summary(
    *,
    crowns: gpd.GeoDataFrame,
    boundaries: gpd.GeoDataFrame,
    cover_mode: str,
) -> pd.DataFrame:
    rows = []

    for _, boundary in boundaries.iterrows():
        district_name = str(boundary["district_name"])
        district_slug = slugify(district_name)
        geom = boundary.geometry

        sub = select_by_centroid(crowns, geom)

        row = summarise_crowns(
            zone_key=district_slug,
            zone_label=district_name,
            zone_description="Leipzig district.",
            zone_geom=geom,
            zone_crowns=sub,
            cover_mode=cover_mode,
        )
        row["district"] = district_name
        row["district_slug"] = district_slug
        rows.append(row)

    df = pd.DataFrame(rows)
    order = {name: i for i, name in enumerate(DISTRICT_ORDER)}
    df["district_order"] = df["district"].map(order).fillna(999).astype(int)

    return df.sort_values("district_order").reset_index(drop=True)


def make_spatial_context_summary(
    *,
    crowns: gpd.GeoDataFrame,
    leipzig_geom,
    forest_geom,
    cover_mode: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    urban_nonforest_geom = leipzig_geom.difference(forest_geom)

    if urban_nonforest_geom.is_empty:
        stop("Urban/non-forest geometry is empty after subtracting forest polygons.")

    zones = [
        {
            "zone_key": "all_leipzig",
            "zone_label": "All Leipzig",
            "zone_description": "Complete mapped Leipzig area.",
            "geometry": leipzig_geom,
        },
        {
            "zone_key": "urban_nonforest_space",
            "zone_label": "Urban / non-forest space",
            "zone_description": "Mapped Leipzig area outside ATKIS AX_Wald forest polygons.",
            "geometry": urban_nonforest_geom,
        },
        {
            "zone_key": "forest_areas",
            "zone_label": "Forest areas",
            "zone_description": "ATKIS AX_Wald forest polygons clipped to Leipzig.",
            "geometry": forest_geom,
        },
    ]

    summary_rows = []
    distribution_rows = []

    for zone in zones:
        print(f"[zone] {zone['zone_label']}")
        zone_crowns = select_by_centroid(crowns, zone["geometry"])

        summary_rows.append(
            summarise_crowns(
                zone_key=zone["zone_key"],
                zone_label=zone["zone_label"],
                zone_description=zone["zone_description"],
                zone_geom=zone["geometry"],
                zone_crowns=zone_crowns,
                cover_mode=cover_mode,
            )
        )

        dist = area_distribution(zone_crowns["crown_area_m2"].to_numpy(dtype=float))
        dist.insert(0, "zone_key", zone["zone_key"])
        dist.insert(1, "zone_label", zone["zone_label"])
        distribution_rows.extend(dist.to_dict("records"))

    return pd.DataFrame(summary_rows), pd.DataFrame(distribution_rows)


def read_forest_mask(path: Path, leipzig_geom) -> Any:
    if not path.is_file():
        stop(f"Missing forest mask: {path}")

    forest = read_vector(path)
    forest_clip = forest.geometry.intersection(leipzig_geom)
    forest_clip = [g for g in forest_clip if g is not None and not g.is_empty]

    if not forest_clip:
        stop("Forest polygons do not overlap the Leipzig boundary.")

    return union_geometries(forest_clip)


def write_latex_table(df: pd.DataFrame, path: Path) -> None:
    tex = df.to_latex(index=False, escape=False, float_format=lambda x: f"{x:.2f}")
    path.write_text(tex, encoding="utf-8")


def print_dry_run(args: argparse.Namespace) -> None:
    map_dir = resolve_path(args.map_dir)
    boundary = resolve_path(args.boundary)
    forest_mask = resolve_path(args.forest_mask)
    output_dir = resolve_path(args.output_dir)
    tree_files = list_tree_files(map_dir, args.candidate_name)

    print("=" * 100)
    print("LEIPZIG MAP STATISTICS DRY RUN")
    print("=" * 100)
    print(f"map_dir:           {map_dir}")
    print(f"candidate_name:    {args.candidate_name}")
    print(f"tree_files_found:  {len(tree_files)}")
    for path in tree_files[:12]:
        print(f"  - {path}")
    print(f"boundary:          {boundary}")
    print(f"forest_mask:       {forest_mask}")
    print(f"output_dir:        {output_dir}")
    print(f"cover_mode:        {args.cover_mode}")
    print("=" * 100)
    print("Dry run only. Statistics were not calculated.")
    print("=" * 100)


def main() -> None:
    args = parse_args()

    if args.dry_run:
        print_dry_run(args)
        return

    map_dir = resolve_path(args.map_dir)
    boundary_path = resolve_path(args.boundary)
    forest_path = resolve_path(args.forest_mask)
    output_dir = resolve_path(args.output_dir)

    table_dir = output_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    tree_files = list_tree_files(map_dir, args.candidate_name)

    if not tree_files:
        stop(f"No final tree-crown GeoPackages found in: {map_dir}")

    if not boundary_path.is_file():
        stop(f"Missing boundary file: {boundary_path}")

    if not forest_path.is_file():
        stop(f"Missing forest mask: {forest_path}")

    print(f"Tree GeoPackages: {len(tree_files)}")
    print(f"Boundary:         {boundary_path}")
    print(f"Forest mask:      {forest_path}")
    print(f"Output dir:       {output_dir}")

    boundaries = read_boundaries(boundary_path)
    leipzig_geom = union_geometries(list(boundaries.geometry))
    forest_geom = read_forest_mask(forest_path, leipzig_geom)

    crowns = read_all_crowns(tree_files)

    district_summary = make_district_summary(
        crowns=crowns,
        boundaries=boundaries,
        cover_mode=args.cover_mode,
    )

    spatial_summary, area_distribution_df = make_spatial_context_summary(
        crowns=crowns,
        leipzig_geom=leipzig_geom,
        forest_geom=forest_geom,
        cover_mode=args.cover_mode,
    )

    citywide_summary = spatial_summary[spatial_summary["zone_key"] == "all_leipzig"].copy()

    district_summary.to_csv(table_dir / "leipzig_district_crown_summary.csv", index=False)
    spatial_summary.to_csv(table_dir / "leipzig_spatial_context_crown_summary.csv", index=False)
    citywide_summary.to_csv(table_dir / "leipzig_citywide_crown_summary.csv", index=False)
    area_distribution_df.to_csv(table_dir / "leipzig_crown_area_distribution_by_context.csv", index=False)

    district_tex = district_summary[
        [
            "district",
            "zone_area_km2",
            "mapped_crowns",
            "crown_density_per_km2",
            "summed_crown_area_ha",
            "crown_cover_pct",
            "mean_crown_area_m2",
            "median_crown_area_m2",
        ]
    ].rename(
        columns={
            "district": "District",
            "zone_area_km2": "Area [km²]",
            "mapped_crowns": "Crowns [n]",
            "crown_density_per_km2": "Crowns [km$^{-2}$]",
            "summed_crown_area_ha": "Summed crown area [ha]",
            "crown_cover_pct": "Crown cover [\\%]",
            "mean_crown_area_m2": "Mean crown area [m²]",
            "median_crown_area_m2": "Median crown area [m²]",
        }
    )

    context_tex = spatial_summary[
        [
            "zone_label",
            "zone_area_km2",
            "mapped_crowns",
            "crown_density_per_km2",
            "summed_crown_area_ha",
            "crown_cover_pct",
            "mean_crown_area_m2",
            "median_crown_area_m2",
        ]
    ].rename(
        columns={
            "zone_label": "Zone",
            "zone_area_km2": "Area [km²]",
            "mapped_crowns": "Crowns [n]",
            "crown_density_per_km2": "Crowns [km$^{-2}$]",
            "summed_crown_area_ha": "Summed crown area [ha]",
            "crown_cover_pct": "Crown cover [\\%]",
            "mean_crown_area_m2": "Mean crown area [m²]",
            "median_crown_area_m2": "Median crown area [m²]",
        }
    )

    write_latex_table(district_tex, table_dir / "leipzig_district_crown_summary_table.tex")
    write_latex_table(context_tex, table_dir / "leipzig_spatial_context_crown_summary_table.tex")

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": "08_make_map_statistics.py",
        "map_dir": str(map_dir),
        "candidate_name": args.candidate_name,
        "tree_files": [str(path) for path in tree_files],
        "boundary": str(boundary_path),
        "forest_mask": str(forest_path),
        "output_dir": str(output_dir),
        "crs": EXPECTED_CRS,
        "cover_mode": args.cover_mode,
        "histogram": (
            f"{AREA_BIN_WIDTH} m² bins from 0 to {AREA_BIN_MAX} m²; "
            f"crowns >{AREA_BIN_MAX} m² excluded from histogram tables only."
        ),
        "zone_definitions": {
            "All Leipzig": "Complete mapped Leipzig area.",
            "Urban / non-forest space": (
                "Mapped Leipzig area outside ATKIS AX_Wald forest polygons."
            ),
            "Forest areas": "ATKIS AX_Wald forest polygons clipped to Leipzig.",
        },
    }

    (output_dir / "map_statistics_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nCity-wide summary:")
    print(citywide_summary.to_string(index=False))

    print("\nSpatial-context summary:")
    print(spatial_summary.to_string(index=False))

    print("\nOutputs:")
    print(f"  {table_dir}")
    print(f"  {output_dir / 'map_statistics_metadata.json'}")


if __name__ == "__main__":
    main()
