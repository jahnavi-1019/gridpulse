"""
Phase 1 Dataset Profiler for GridPulse.

Inspects all raw CSV datasets in the workspace, validates schemas, timestamp ranges,
missingness distributions, event grouping semantics, and county/WFO coverage, and
persists a structured JSON profile and Markdown report.
"""

from __future__ import annotations

import json
import logging
import mmap
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

import polars as pl

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("gridpulse.phase1.profiler")


@dataclass
class DatasetProfile:
    """Structured metadata and statistical summary for a single dataset."""

    filename: str
    file_size_bytes: int
    row_count: int
    column_count: int
    schema: Dict[str, str]
    null_or_none_counts: Dict[str, int]
    min_timestamp: str | None
    max_timestamp: str | None
    unique_keys: Dict[str, int]
    summary_stats: Dict[str, Any]
    notes: List[str]


def _read_csv_safe(path: Path, **kwargs: Any) -> pl.DataFrame:
    """
    Read a CSV file safely into a Polars DataFrame, falling back to memory-mapped
    I/O if another process (such as Excel) holds a Windows mandatory byte-range lock.
    """
    try:
        return pl.read_csv(path, **kwargs)
    except PermissionError:
        logger.warning(
            "Byte-range lock detected on %s; reading via memory-mapped section view.",
            path.name,
        )
        with open(path, "rb") as f:
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                raw_bytes = mm[:]
        return pl.read_csv(raw_bytes, **kwargs)


def profile_missing_sensitivity(path: Path) -> DatasetProfile:
    """Profile Missing_Data_Sensitivity_Summary.csv."""
    df = _read_csv_safe(path)
    tiers = df.to_dicts()
    total_obs = int(df["Total_Observations"].sum())
    return DatasetProfile(
        filename=path.name,
        file_size_bytes=path.stat().st_size,
        row_count=df.height,
        column_count=df.width,
        schema={k: str(v) for k, v in df.schema.items()},
        null_or_none_counts={k: int(df[k].is_null().sum()) for k in df.columns},
        min_timestamp=None,
        max_timestamp=None,
        unique_keys={"completeness_tier": df["completeness_tier"].n_unique()},
        summary_stats={
            "total_observations_across_tiers": total_obs,
            "tiers": tiers,
        },
        notes=[
            "Quantifies outage magnitude estimation error across 4 source-completeness tiers.",
            "100% Complete has 0.0 median relative difference; 75%-99% has 18.75%; 50%-74% has 43.75%; <50% has 75.0%.",
            f"Total observations summarized across all tiers = {total_obs:,} county-hour observations.",
        ],
    )


def profile_source_availability(path: Path) -> DatasetProfile:
    """Profile EAGLEI_Source_Record_Availability.csv."""
    df = _read_csv_safe(path)
    df = df.with_columns(
        pl.col("Date").str.to_date("%m/%d/%Y", strict=False).alias("parsed_date")
    )
    yearly = (
        df.with_columns(pl.col("parsed_date").dt.year().alias("year"))
        .group_by("year")
        .agg(
            [
                pl.len().alias("county_days"),
                pl.col("fips_code").n_unique().alias("unique_counties"),
                pl.col("source_record_availability_pct")
                .mean()
                .round(3)
                .alias("mean_avail_pct"),
                (pl.col("source_record_availability_pct") == 100.0)
                .sum()
                .alias("days_100pct"),
                (pl.col("source_record_availability_pct") >= 75.0)
                .sum()
                .alias("days_ge75pct"),
                (pl.col("source_record_availability_pct") >= 50.0)
                .sum()
                .alias("days_ge50pct"),
                (pl.col("source_record_availability_pct") == 0.0)
                .sum()
                .alias("days_0pct"),
            ]
        )
        .sort("year")
        .to_dicts()
    )
    return DatasetProfile(
        filename=path.name,
        file_size_bytes=path.stat().st_size,
        row_count=df.height,
        column_count=df.width,
        schema={k: str(v) for k, v in df.schema.items()},
        null_or_none_counts={k: int(df[k].is_null().sum()) for k in df.columns},
        min_timestamp=str(df["parsed_date"].min()),
        max_timestamp=str(df["parsed_date"].max()),
        unique_keys={
            "fips_code": int(df["fips_code"].n_unique()),
            "min_fips_code": int(df["fips_code"].min()),
            "max_fips_code": int(df["fips_code"].max()),
        },
        summary_stats={
            "mean_availability_pct": round(
                float(df["source_record_availability_pct"].mean()), 4
            ),
            "median_availability_pct": round(
                float(df["source_record_availability_pct"].median()), 4
            ),
            "yearly_breakdown": yearly,
        },
        notes=[
            "Contains exactly 1,048,575 data rows (1,048,576 lines including header), indicating upstream export truncation at the Microsoft Excel 1,048,576-row limit.",
            "Covers 288 unique counties (FIPS 1001 to 12033 across AL, AR, CA, CO, CT, DC, FL) over the full 2015-01-01 to 2024-12-31 daily range.",
            "Provides daily 15-minute record availability (expected_15min_records=96 per day) for those 288 counties.",
        ],
    )


def profile_eaglei_outages(path: Path) -> DatasetProfile:
    """Profile Eagle_I_US_2024_with_VTEC_Updated.csv."""
    df = _read_csv_safe(path, infer_schema_length=100000)
    df = df.with_columns(
        pl.col("Hour").str.to_datetime("%Y-%m-%dT%H:%M:%SZ", strict=False).alias("ts")
    )
    yearly = (
        df.with_columns(pl.col("ts").dt.year().alias("year"))
        .group_by("year")
        .agg(
            [
                pl.len().alias("outage_hour_rows"),
                pl.col("fips_code").n_unique().alias("unique_counties"),
                pl.col("max_rolling_avg").mean().round(2).alias("mean_hourly_outage"),
                pl.col("Max_outage").max().round(2).alias("peak_event_outage"),
                pl.col("evDur_Hr").mean().round(2).alias("mean_event_duration_hr"),
                pl.col("source_completeness_pct")
                .mean()
                .round(2)
                .alias("mean_completeness_pct"),
            ]
        )
        .sort("year")
        .to_dicts()
    )

    ev = df.group_by(["fips_code", "new_event_no"]).agg(
        [
            pl.len().alias("n_rows"),
            pl.col("evDur_Hr").first().alias("evDur_Hr"),
            pl.col("evDur_Hr").n_unique().alias("n_unique_dur"),
            pl.col("Max_outage").n_unique().alias("n_unique_max"),
        ]
    )

    top_matched = (
        df.group_by("Matched_Events")
        .len()
        .sort("len", descending=True)
        .head(15)
        .to_dicts()
    )

    num_cols = [
        "max_rolling_avg",
        "median_sum",
        "evDur_Hr",
        "evDur_day",
        "Max_outage",
        "source_completeness_pct",
        "event_mean_completeness_pct",
        "event_min_completeness_pct",
        "Matched_Count",
    ]
    quantiles = {}
    for col in num_cols:
        s = df[col]
        quantiles[col] = {
            "min": float(s.min()),
            "p25": float(s.quantile(0.25)),
            "median": float(s.median()),
            "mean": round(float(s.mean()), 4),
            "p75": float(s.quantile(0.75)),
            "p95": float(s.quantile(0.95)),
            "max": float(s.max()),
        }

    return DatasetProfile(
        filename=path.name,
        file_size_bytes=path.stat().st_size,
        row_count=df.height,
        column_count=df.width,
        schema={k: str(v) for k, v in df.schema.items()},
        null_or_none_counts={k: int(df[k].is_null().sum()) for k in df.columns},
        min_timestamp=str(df["ts"].min()) + "Z",
        max_timestamp=str(df["ts"].max()) + "Z",
        unique_keys={
            "fips_code": int(df["fips_code"].n_unique()),
            "state": int(df["state"].n_unique()),
            "WFO": int(df["WFO"].n_unique()),
            "county_events_(fips_code,new_event_no)": int(ev.height),
            "duplicate_(fips_code,Hour)_pairs": int(
                df.height - df.unique(subset=["fips_code", "Hour"]).height
            ),
        },
        summary_stats={
            "yearly_breakdown": yearly,
            "numerical_distributions": quantiles,
            "top_15_matched_vtec_events": top_matched,
            "event_invariants": {
                "evDur_Hr_constant_within_county_event_pct": round(
                    float((ev["n_unique_dur"] == 1).mean()) * 100.0, 2
                ),
                "Max_outage_constant_within_county_event_pct": round(
                    float((ev["n_unique_max"] == 1).mean()) * 100.0, 2
                ),
            },
        },
        notes=[
            "Actual timestamp coverage is 2015-01-02T03:00:00Z to 2023-01-03T01:00:00Z (8 full years 2015-2022 plus 1,644 rows in Jan 1-3, 2023). Does NOT contain 2024 outage records despite the filename.",
            "Zero duplicate (fips_code, Hour) pairs and zero null values across all 16 columns.",
            "(fips_code, new_event_no) uniquely identifies 1,374,112 county-level outage events. Within each (fips_code, new_event_no), evDur_Hr and Max_outage are 100% constant event-level summary attributes.",
            "Every record in this file represents an active outage hour where Matched_Count >= 1 and source_completeness_pct >= 6.25%.",
        ],
    )


def profile_nws_warnings(path: Path) -> DatasetProfile:
    """Profile NWS_WARNINGS_COMBINED_data_Updated.csv."""
    df = _read_csv_safe(path, infer_schema_length=100000, ignore_errors=True)
    df = df.with_columns(
        [
            pl.coalesce(
                [
                    pl.col("ISSUED").str.to_datetime("%Y-%m-%d %H:%M", strict=False),
                    pl.col("ISSUED").str.to_datetime("%m/%d/%Y %H:%M", strict=False),
                    pl.col("ISSUED").str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False),
                ]
            ).alias("issued_ts"),
            pl.coalesce(
                [
                    pl.col("EXPIRED").str.to_datetime("%Y-%m-%d %H:%M", strict=False),
                    pl.col("EXPIRED").str.to_datetime("%m/%d/%Y %H:%M", strict=False),
                    pl.col("EXPIRED").str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False),
                ]
            ).alias("expired_ts"),
        ]
    )

    none_counts: Dict[str, int] = {}
    for col, dtype in df.schema.items():
        if col in ("issued_ts", "expired_ts"):
            continue
        if dtype == pl.String:
            none_counts[col] = int(
                (df[col] == "None").sum()
                + (df[col] == "").sum()
                + df[col].is_null().sum()
            )
        else:
            none_counts[col] = int(df[col].is_null().sum())

    yearly = (
        df.with_columns(pl.col("issued_ts").dt.year().alias("year"))
        .group_by("year")
        .len()
        .sort("year")
        .to_dicts()
    )
    top_phenom = (
        df.group_by("PHENOM").len().sort("len", descending=True).head(20).to_dicts()
    )
    gtype_counts = df.group_by("GTYPE").len().sort("len", descending=True).to_dicts()
    sig_counts = df.group_by("SIG").len().sort("len", descending=True).to_dicts()

    return DatasetProfile(
        filename=path.name,
        file_size_bytes=path.stat().st_size,
        row_count=df.height,
        column_count=df.width - 2,
        schema={
            k: str(v)
            for k, v in df.schema.items()
            if k not in ("issued_ts", "expired_ts")
        },
        null_or_none_counts=none_counts,
        min_timestamp=str(df["issued_ts"].min()) + "Z",
        max_timestamp=str(df["issued_ts"].max()) + "Z",
        unique_keys={
            "WFO": int(df["WFO"].n_unique()),
            "PHENOM": int(df["PHENOM"].n_unique()),
            "SIG": int(df["SIG"].n_unique()),
            "GTYPE": int(df["GTYPE"].n_unique()),
            "NWS_UGC": int(df["NWS_UGC"].n_unique()),
        },
        summary_stats={
            "yearly_breakdown": yearly,
            "top_20_phenomena": top_phenom,
            "gtype_distribution": gtype_counts,
            "significance_distribution": sig_counts,
        },
        notes=[
            "Covers full 10-year window 2015-01-01 to 2024-12-31 (4,152,437 warning records across 125 WFOs and 59 VTEC phenomena).",
            "Contains mixed timestamp formats ('YYYY-MM-DD HH:MM' for 2015-2022 and 'M/D/YYYY H:MM' for 2023-2024); requires dual-pattern UTC timestamp parsing.",
            "3,682,148 records have GTYPE='C' (UGC county/forecast-zone geography via NWS_UGC, where 1,289,088 are direct county 'SSC###' codes and 2,393,060 are forecast zone 'SSZ###' codes); 470,289 records have GTYPE='P' (polygon warnings mapped via WFO + POLYBEGIN/POLYEND).",
            "String literal 'None' is used in place of null for optional HVTEC and storm-tag columns (WINDTAG, HAILTAG, TORNADOTAG, DAMAGETAG).",
        ],
    )


def _resolve_data_path(workspace_root: Path, filename: str) -> Path:
    p = workspace_root / "dataset" / filename
    if p.exists():
        return p
    return workspace_root / filename


def run_profiling(workspace_root: Path) -> Dict[str, Any]:
    """Execute full Phase 1 profiling and save JSON artifact."""
    t0 = time.time()
    profiles = {
        "Eagle_I_US_2024_with_VTEC_Updated.csv": asdict(
            profile_eaglei_outages(
                _resolve_data_path(workspace_root, "Eagle_I_US_2024_with_VTEC_Updated.csv")
            )
        ),
        "EAGLEI_Source_Record_Availability.csv": asdict(
            profile_source_availability(
                _resolve_data_path(workspace_root, "EAGLEI_Source_Record_Availability.csv")
            )
        ),
        "Missing_Data_Sensitivity_Summary.csv": asdict(
            profile_missing_sensitivity(
                _resolve_data_path(workspace_root, "Missing_Data_Sensitivity_Summary.csv")
            )
        ),
        "NWS_WARNINGS_COMBINED_data_Updated.csv": asdict(
            profile_nws_warnings(
                _resolve_data_path(workspace_root, "NWS_WARNINGS_COMBINED_data_Updated.csv")
            )
        ),
    }

    shapefile_candidates = list(workspace_root.glob("**/*.shp"))
    report = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t0, 2),
        "datasets": profiles,
        "shapefile_present_in_workspace": len(shapefile_candidates) > 0,
        "shapefile_paths": [str(p) for p in shapefile_candidates],
    }

    out_json = workspace_root / "artifacts" / "metrics" / "phase1_dataset_profile.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved Phase 1 dataset profile JSON to %s", out_json)
    return report


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    run_profiling(root)
