"""
Phase 3: US County Geospatial Graph & Interactive Map Geometry Builder.

Reads the official US Census Bureau Cartographic Boundary County Shapefile
(cb_2022_us_county_500k.shp), aligns it with the 3,010 counties present in
Eagle_I_US_2024_with_VTEC_Updated.csv, and constructs:
1. County metadata catalog with exact (lat, lon) centroids, WFO, state, county name,
   and simplified polygon coordinates for the interactive US map.
2. Queen-contiguity physical county adjacency edges (shared boundary / k-NN fallback
   for island counties) + shared-WFO weather corridor edges + edge distance weights.
3. Neighbor lookup dictionary for computing neighboring-county outage and weather
   spillover features in Phase 3.
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import polars as pl
import shapefile  # pyshp
from shapely.geometry import shape
from shapely.strtree import STRtree

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("gridpulse.graph.builder")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two (lat, lon) points."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def build_county_graph_and_catalog(workspace_root: Path) -> Dict[str, Any]:
    """
    Build the US county spatial graph, neighbor list, and frontend map catalog.
    """
    t0 = time.time()
    shp_path = (
        workspace_root
        / "dataset"
        / "cb_2022_us_county_500k"
        / "cb_2022_us_county_500k.shp"
    )
    if not shp_path.exists():
        shp_path = (
            workspace_root
            / "data"
            / "raw"
            / "cb_2022_us_county_500k"
            / "cb_2022_us_county_500k.shp"
        )
    outage_csv = workspace_root / "dataset" / "Eagle_I_US_2024_with_VTEC_Updated.csv"
    if not outage_csv.exists():
        outage_csv = workspace_root / "Eagle_I_US_2024_with_VTEC_Updated.csv"
    avail_csv = workspace_root / "dataset" / "EAGLEI_Source_Record_Availability.csv"
    if not avail_csv.exists():
        avail_csv = workspace_root / "EAGLEI_Source_Record_Availability.csv"

    logger.info("Extracting unique county metadata from %s ...", outage_csv.name)
    df_out = pl.read_csv(
        outage_csv,
        columns=[
            "fips_code",
            "state",
            "county",
            "WFO",
            "median_sum",
            "max_rolling_avg",
            "Max_outage",
            "evDur_Hr",
            "source_completeness_pct",
            "new_event_no",
        ],
        infer_schema_length=100000,
    ).with_columns(
        pl.col("fips_code").cast(pl.String).str.pad_start(5, "0").alias("fips_code")
    )

    county_stats = (
        df_out.group_by("fips_code")
        .agg(
            [
                pl.col("state").first().alias("state"),
                pl.col("county").first().alias("county_name"),
                pl.col("WFO").mode().first().alias("wfo"),
                pl.col("median_sum").median().round(4).alias("baseline_median_sum"),
                pl.len().alias("total_outage_hours_2015_2022"),
                pl.col("new_event_no").n_unique().alias("total_outage_events"),
                pl.col("max_rolling_avg").mean().round(2).alias("hist_mean_hourly_outage"),
                pl.col("Max_outage").max().round(2).alias("hist_peak_outage"),
                pl.col("evDur_Hr").mean().round(2).alias("hist_mean_duration_hr"),
                pl.col("source_completeness_pct")
                .mean()
                .round(2)
                .alias("mean_source_completeness_pct"),
            ]
        )
        .sort("fips_code")
    )

    # Join daily availability summary where present (276 overlapping counties)
    df_avail = (
        pl.read_csv(avail_csv)
        .with_columns(
            pl.col("fips_code").cast(pl.String).str.pad_start(5, "0").alias("fips_code")
        )
        .group_by("fips_code")
        .agg(
            [
                pl.col("source_record_availability_pct")
                .mean()
                .round(2)
                .alias("daily_file_mean_avail_pct"),
                (pl.col("source_record_availability_pct") >= 50.0)
                .mean()
                .round(4)
                .alias("daily_verified_days_ratio"),
            ]
        )
    )

    county_stats = county_stats.join(df_avail, on="fips_code", how="left").with_columns(
        [
            pl.col("daily_file_mean_avail_pct").is_not_null().alias("has_daily_avail_file"),
            pl.coalesce(
                [pl.col("daily_file_mean_avail_pct"), pl.col("mean_source_completeness_pct")]
            ).alias("effective_completeness_pct"),
        ]
    )

    logger.info("Reading US Census County Shapefile from %s ...", shp_path)
    sf = shapefile.Reader(str(shp_path))
    field_names = [f[0] for f in sf.fields[1:]]

    shp_geoms: Dict[str, Any] = {}
    shp_centroids: Dict[str, Tuple[float, float]] = {}
    shp_area_km2: Dict[str, float] = {}

    for sr in sf.iterShapeRecords():
        rec = dict(zip(field_names, sr.record))
        geoid = str(rec.get("GEOID", "")).zfill(5)
        geom = shape(sr.shape.__geo_interface__)
        centroid = geom.centroid
        shp_geoms[geoid] = geom
        shp_centroids[geoid] = (round(float(centroid.y), 5), round(float(centroid.x), 5))
        aland = float(rec.get("ALAND", 0) or 0)
        shp_area_km2[geoid] = round(aland / 1e6, 2)

    # Align all 3,010 counties with shapefile geometries
    fips_list = county_stats["fips_code"].to_list()
    fips_to_idx = {f: idx for idx, f in enumerate(fips_list)}

    lats: List[float] = []
    lons: List[float] = []
    areas: List[float] = []
    ordered_geoms: List[Any] = []
    valid_geom_indices: List[int] = []

    # Compute state fallback centroids in case a legacy FIPS code changed (e.g. Shannon -> Oglala Lakota 46113/46102)
    state_prefix_coords: Dict[str, List[Tuple[float, float]]] = {}
    for geoid, (lat, lon) in shp_centroids.items():
        state_prefix_coords.setdefault(geoid[:2], []).append((lat, lon))

    for idx, fips in enumerate(fips_list):
        if fips in shp_centroids:
            lat, lon = shp_centroids[fips]
            area = shp_area_km2[fips]
            geom = shp_geoms[fips]
            ordered_geoms.append(geom)
            valid_geom_indices.append(idx)
        else:
            # Handle historical FIPS renumbering (e.g. 46113 -> 46102, 51515 -> 51019)
            remap = {"46113": "46102", "51515": "51019", "02270": "02158"}
            mapped = remap.get(fips)
            if mapped and mapped in shp_centroids:
                lat, lon = shp_centroids[mapped]
                area = shp_area_km2[mapped]
                ordered_geoms.append(shp_geoms[mapped])
                valid_geom_indices.append(idx)
            else:
                pts = state_prefix_coords.get(fips[:2], [(39.8283, -98.5795)])
                lat = round(float(np.mean([p[0] for p in pts])), 5)
                lon = round(float(np.mean([p[1] for p in pts])), 5)
                area = 1000.0
                ordered_geoms.append(None)
        lats.append(lat)
        lons.append(lon)
        areas.append(area)

    county_stats = county_stats.with_columns(
        [
            pl.Series("node_idx", list(range(len(fips_list))), dtype=pl.Int32),
            pl.Series("lat", lats, dtype=pl.Float64),
            pl.Series("lon", lons, dtype=pl.Float64),
            pl.Series("area_km2", areas, dtype=pl.Float64),
            (
                ~pl.col("fips_code").str.slice(0, 2).is_in(["02", "15", "60", "66", "69", "72", "78"])
            ).alias("is_conus"),
        ]
    )

    # Construct Queen-contiguity physical adjacency via Shapely STRtree
    logger.info("Constructing Queen-contiguity county border graph via spatial index...")
    non_null_geoms = [ordered_geoms[i] for i in valid_geom_indices]
    tree = STRtree(non_null_geoms)

    adj_neighbors: Dict[int, Set[int]] = {i: set() for i in range(len(fips_list))}
    physical_edges: List[Tuple[int, int, float, int]] = []  # (src, dst, dist_km, edge_type=0)

    for tree_pos, src_idx in enumerate(valid_geom_indices):
        src_geom = non_null_geoms[tree_pos]
        candidate_positions = tree.query(src_geom)
        for cand_pos in candidate_positions:
            dst_idx = valid_geom_indices[int(cand_pos)]
            if src_idx >= dst_idx:
                continue
            dst_geom = non_null_geoms[int(cand_pos)]
            if src_geom.touches(dst_geom) or src_geom.intersects(dst_geom):
                dist = haversine_km(lats[src_idx], lons[src_idx], lats[dst_idx], lons[dst_idx])
                adj_neighbors[src_idx].add(dst_idx)
                adj_neighbors[dst_idx].add(src_idx)
                physical_edges.append((src_idx, dst_idx, round(dist, 2), 0))
                physical_edges.append((dst_idx, src_idx, round(dist, 2), 0))

    # Connect any isolated/island counties to their 3 nearest geographical neighbors
    for i in range(len(fips_list)):
        if len(adj_neighbors[i]) == 0:
            dists = []
            for j in range(len(fips_list)):
                if i != j:
                    dists.append((haversine_km(lats[i], lons[i], lats[j], lons[j]), j))
            dists.sort(key=lambda x: x[0])
            for dist, j in dists[:3]:
                adj_neighbors[i].add(j)
                adj_neighbors[j].add(i)
                physical_edges.append((i, j, round(dist, 2), 0))
                physical_edges.append((j, i, round(dist, 2), 0))

    # Add WFO Weather-Corridor edges (connecting each county to up to 5 nearest counties sharing the same WFO)
    wfo_list = county_stats["wfo"].to_list()
    wfo_groups: Dict[str, List[int]] = {}
    for idx, wfo in enumerate(wfo_list):
        if wfo:
            wfo_groups.setdefault(wfo, []).append(idx)

    wfo_edges: List[Tuple[int, int, float, int]] = []  # edge_type=1
    for wfo, members in wfo_groups.items():
        for i in members:
            candidates = []
            for j in members:
                if i != j and j not in adj_neighbors[i]:
                    candidates.append((haversine_km(lats[i], lons[i], lats[j], lons[j]), j))
            candidates.sort(key=lambda x: x[0])
            for dist, j in candidates[:3]:
                wfo_edges.append((i, j, round(dist, 2), 1))

    all_edges = physical_edges + wfo_edges
    df_edges = pl.DataFrame(
        {
            "src_idx": [e[0] for e in all_edges],
            "dst_idx": [e[1] for e in all_edges],
            "src_fips": [fips_list[e[0]] for e in all_edges],
            "dst_fips": [fips_list[e[1]] for e in all_edges],
            "dist_km": [e[2] for e in all_edges],
            "edge_type": [e[3] for e in all_edges],  # 0=physical border, 1=shared WFO corridor
            "edge_weight": [round(float(math.exp(-e[2] / 100.0)), 5) for e in all_edges],
        }
    ).unique(subset=["src_idx", "dst_idx"])

    # Add neighbor count and neighbor FIPS list to county catalog
    neighbor_counts = [len(adj_neighbors[i]) for i in range(len(fips_list))]
    neighbor_fips_json = [
        json.dumps(sorted([fips_list[n] for n in adj_neighbors[i]]))
        for i in range(len(fips_list))
    ]
    county_stats = county_stats.with_columns(
        [
            pl.Series("num_physical_neighbors", neighbor_counts, dtype=pl.Int32),
            pl.Series("neighbor_fips_json", neighbor_fips_json, dtype=pl.String),
        ]
    )

    out_dir = workspace_root / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    catalog_path = out_dir / "county_catalog.parquet"
    edges_path = out_dir / "county_adjacency.parquet"
    county_stats.write_parquet(catalog_path)
    df_edges.write_parquet(edges_path)

    # Save JSON lookup for backend & frontend fast interactive map rendering
    frontend_counties = county_stats.select(
        [
            "fips_code",
            "node_idx",
            "state",
            "county_name",
            "wfo",
            "lat",
            "lon",
            "area_km2",
            "is_conus",
            "baseline_median_sum",
            "total_outage_hours_2015_2022",
            "total_outage_events",
            "hist_mean_hourly_outage",
            "hist_peak_outage",
            "hist_mean_duration_hr",
            "effective_completeness_pct",
            "has_daily_avail_file",
            "num_physical_neighbors",
            "neighbor_fips_json",
        ]
    ).to_dicts()

    json_path = out_dir / "county_map_points.json"
    json_path.write_text(json.dumps(frontend_counties), encoding="utf-8")

    summary = {
        "num_counties": len(fips_list),
        "num_conus_counties": int(county_stats["is_conus"].sum()),
        "num_physical_directed_edges": len(physical_edges),
        "num_wfo_corridor_edges": len(wfo_edges),
        "total_unique_directed_edges": df_edges.height,
        "mean_physical_degree": round(float(np.mean(neighbor_counts)), 2),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    logger.info("County graph & catalog built successfully: %s", summary)
    return summary


if __name__ == "__main__":
    build_county_graph_and_catalog(Path(__file__).resolve().parents[2])
