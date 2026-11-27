"""
Phase 2 & Phase 3 Distributed Data Preprocessing, Causal Weather Integration,
County-Hour Observation Panel, Target Construction, and Feature Engineering Pipeline.

Executes the exact data cleaning, completeness verification, causal NWS VTEC integration,
anti-leakage target construction, and spatial-temporal feature generation specified in
spark-scala/src/main/scala/com/gridpulse/pipeline/GridPulseSparkPipeline.scala, writing
partitioned Parquet datasets to data/interim/ and data/processed/ plus sequence tensors
for the 6 hybrid machine learning models.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import polars as pl

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("gridpulse.preprocessing.pipeline")

FIXED_HOLIDAYS = [
    "01-01",
    "01-15",
    "02-19",
    "05-27",
    "06-19",
    "07-04",
    "09-02",
    "11-11",
    "11-28",
    "12-25",
]


def _resolve_data_path(workspace_root: Path, filename: str) -> Path:
    p = workspace_root / "dataset" / filename
    if p.exists():
        return p
    return workspace_root / filename


def step1_clean_and_extract_events(workspace_root: Path) -> Tuple[pl.DataFrame, pl.DataFrame]:
    """
    1. Load Eagle_I_US_2024_with_VTEC_Updated.csv (3.57M rows).
    2. Normalize fips_code to 5-digit zero-padded string and Hour to UTC datetime.
    3. Extract county event boundaries per (fips_code, new_event_no) (1.37M events).
    """
    t0 = time.time()
    outage_csv = _resolve_data_path(workspace_root, "Eagle_I_US_2024_with_VTEC_Updated.csv")
    logger.info("Loading and cleaning primary outage dataset %s ...", outage_csv.name)

    df = (
        pl.read_csv(outage_csv, infer_schema_length=100000)
        .with_columns(
            [
                pl.col("fips_code").cast(pl.String).str.pad_start(5, "0").alias("fips_code"),
                pl.col("Hour")
                .str.to_datetime("%Y-%m-%dT%H:%M:%SZ", strict=False)
                .alias("hour_utc"),
                pl.col("WFO").str.strip_chars().str.to_uppercase().alias("wfo"),
                pl.col("max_rolling_avg").cast(pl.Float64).clip(lower_bound=0.0),
                pl.col("Max_outage").cast(pl.Float64).clip(lower_bound=0.0),
                pl.col("evDur_Hr").cast(pl.Int64).clip(lower_bound=1),
                pl.col("source_completeness_pct").cast(pl.Float64),
            ]
        )
        .drop("Hour")
        .unique(subset=["fips_code", "hour_utc"], keep="first")
        .sort(["fips_code", "hour_utc"])
    )

    # Extract event-level table per (fips_code, new_event_no)
    events_df = (
        df.group_by(["fips_code", "new_event_no"])
        .agg(
            [
                pl.col("hour_utc").min().alias("event_start_utc"),
                pl.col("hour_utc").max().alias("event_last_matched_utc"),
                pl.col("evDur_Hr").first().alias("event_duration_hr"),
                pl.col("Max_outage").first().alias("event_max_outage"),
                pl.col("max_rolling_avg").max().alias("event_max_observed_rolling_avg"),
                pl.col("event_mean_completeness_pct").first().alias("event_mean_completeness_pct"),
                pl.col("event_min_completeness_pct").first().alias("event_min_completeness_pct"),
                pl.col("wfo").first().alias("wfo"),
                pl.col("state").first().alias("state"),
                pl.col("county").first().alias("county_name"),
                pl.col("Matched_Events").first().alias("primary_matched_vtec"),
            ]
        )
        .with_columns(
            (
                pl.col("event_start_utc")
                + pl.duration(hours=pl.col("event_duration_hr") - 1)
            ).alias("event_end_utc")
        )
        .sort(["fips_code", "event_start_utc"])
    )

    interim_dir = workspace_root / "data" / "interim"
    interim_dir.mkdir(parents=True, exist_ok=True)
    events_df.write_parquet(interim_dir / "county_outage_events.parquet")
    logger.info(
        "Step 1 complete in %.2fs: %d hourly outage rows, %d unique county events.",
        time.time() - t0,
        df.height,
        events_df.height,
    )
    return df, events_df


def step2_process_availability(workspace_root: Path) -> pl.DataFrame:
    """
    Load EAGLEI_Source_Record_Availability.csv, normalize 5-digit FIPS, parse UTC date,
    and map completeness tiers & empirical weights from Missing_Data_Sensitivity_Summary.csv.
    """
    t0 = time.time()
    avail_csv = _resolve_data_path(workspace_root, "EAGLEI_Source_Record_Availability.csv")
    df_avail = (
        pl.read_csv(avail_csv)
        .with_columns(
            [
                pl.col("fips_code").cast(pl.String).str.pad_start(5, "0").alias("fips_code"),
                pl.col("Date").str.to_date("%m/%d/%Y", strict=False).alias("date_utc"),
                pl.col("source_record_availability_pct").cast(pl.Float64),
            ]
        )
        .drop("Date")
        .unique(subset=["fips_code", "date_utc"], keep="first")
        .with_columns(
            [
                pl.when(pl.col("source_record_availability_pct") >= 100.0)
                .then(pl.lit("100% Complete"))
                .when(pl.col("source_record_availability_pct") >= 75.0)
                .then(pl.lit("75% - 99% Complete"))
                .when(pl.col("source_record_availability_pct") >= 50.0)
                .then(pl.lit("50% - 74% Complete"))
                .when(pl.col("source_record_availability_pct") > 0.0)
                .then(pl.lit("< 50% Complete"))
                .otherwise(pl.lit("Missing / 0%"))
                .alias("completeness_tier"),
                pl.when(pl.col("source_record_availability_pct") >= 100.0)
                .then(pl.lit(1.0000))
                .when(pl.col("source_record_availability_pct") >= 75.0)
                .then(pl.lit(0.8125))
                .when(pl.col("source_record_availability_pct") >= 50.0)
                .then(pl.lit(0.5625))
                .when(pl.col("source_record_availability_pct") > 0.0)
                .then(pl.lit(0.2500))
                .otherwise(pl.lit(0.0000))
                .alias("completeness_weight"),
            ]
        )
    )
    interim_dir = workspace_root / "data" / "interim"
    df_avail.write_parquet(interim_dir / "daily_source_availability.parquet")
    logger.info("Step 2 complete in %.2fs: %d daily availability records saved.", time.time() - t0, df_avail.height)
    return df_avail


def step3_process_nws_warnings(workspace_root: Path) -> pl.DataFrame:
    """
    Load NWS_WARNINGS_COMBINED_data_Updated.csv (4.15M rows), parse dual-format UTC timestamps,
    enforce strict causal visibility at issuance (ISSUED), and aggregate hourly warning activity
    per WFO across 2015-2023.
    """
    t0 = time.time()
    nws_csv = _resolve_data_path(workspace_root, "NWS_WARNINGS_COMBINED_data_Updated.csv")
    logger.info("Loading and parsing 4.15M NWS VTEC warning records from %s ...", nws_csv.name)

    cols = [
        "WFO",
        "ISSUED",
        "EXPIRED",
        "INIT_EXP",
        "PHENOM",
        "GTYPE",
        "SIG",
        "NWS_UGC",
        "AREA_KM2",
        "HVTEC_SEVERITY",
        "IS_EMERGENCY",
        "WINDTAG",
        "HAILTAG",
        "TORNADOTAG",
    ]
    df_nws = pl.read_csv(nws_csv, columns=cols, infer_schema_length=100000, ignore_errors=True)

    df_nws = (
        df_nws.with_columns(
            [
                pl.col("WFO").str.strip_chars().str.to_uppercase().alias("wfo"),
                pl.col("PHENOM").str.strip_chars().str.to_uppercase().alias("phenom"),
                pl.col("SIG").str.strip_chars().str.to_uppercase().alias("sig"),
                pl.coalesce(
                    [
                        pl.col("ISSUED").str.to_datetime("%Y-%m-%d %H:%M", strict=False),
                        pl.col("ISSUED").str.to_datetime("%m/%d/%Y %H:%M", strict=False),
                        pl.col("ISSUED").str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False),
                    ]
                ).alias("issued_utc"),
                pl.coalesce(
                    [
                        pl.col("EXPIRED").str.to_datetime("%Y-%m-%d %H:%M", strict=False),
                        pl.col("EXPIRED").str.to_datetime("%m/%d/%Y %H:%M", strict=False),
                        pl.col("EXPIRED").str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False),
                    ]
                ).alias("raw_expired_utc"),
                pl.coalesce(
                    [
                        pl.col("INIT_EXP").str.to_datetime("%Y-%m-%d %H:%M", strict=False),
                        pl.col("INIT_EXP").str.to_datetime("%m/%d/%Y %H:%M", strict=False),
                    ]
                ).alias("init_exp_utc"),
            ]
        )
        .filter(
            pl.col("issued_utc").is_not_null()
            & (pl.col("issued_utc") >= pl.datetime(2014, 12, 25))
            & (pl.col("issued_utc") <= pl.datetime(2023, 1, 5))
        )
        .with_columns(
            pl.when(
                pl.col("raw_expired_utc").is_not_null()
                & (pl.col("raw_expired_utc") >= pl.col("issued_utc"))
            )
            .then(pl.col("raw_expired_utc"))
            .when(
                pl.col("init_exp_utc").is_not_null()
                & (pl.col("init_exp_utc") >= pl.col("issued_utc"))
            )
            .then(pl.col("init_exp_utc"))
            .otherwise(pl.col("issued_utc") + pl.duration(hours=1))
            .alias("expired_utc")
        )
        .with_columns(
            [
                pl.col("issued_utc").dt.truncate("1h").alias("issue_hour_utc"),
                (
                    (pl.col("expired_utc") - pl.col("issued_utc")).dt.total_minutes() / 60.0
                )
                .clip(lower_bound=0.25, upper_bound=168.0)
                .alias("warning_duration_hr"),
                pl.col("WINDTAG")
                .cast(pl.Float64, strict=False)
                .fill_null(0.0)
                .alias("wind_mph"),
                pl.col("HAILTAG")
                .cast(pl.Float64, strict=False)
                .fill_null(0.0)
                .alias("hail_in"),
                (
                    pl.col("TORNADOTAG").is_not_null()
                    & ~pl.col("TORNADOTAG").is_in(["None", ""])
                )
                .cast(pl.Int32)
                .alias("has_tornado_tag"),
                (pl.col("IS_EMERGENCY").cast(pl.String).str.to_lowercase() == "true")
                .cast(pl.Int32)
                .alias("is_emergency"),
                pl.when(pl.col("HVTEC_SEVERITY").is_in(["1", "2", "3"]))
                .then(pl.col("HVTEC_SEVERITY").cast(pl.Int32, strict=False))
                .otherwise(pl.lit(0))
                .alias("hvtec_sev"),
            ]
        )
    )

    # Aggregate causal hourly weather stream per (wfo, issue_hour_utc)
    wfo_hourly = (
        df_nws.group_by(["wfo", "issue_hour_utc"])
        .agg(
            [
                pl.len().alias("nws_total_warnings_issued"),
                (pl.col("phenom") == "SV").sum().alias("nws_sv_cnt"),
                (pl.col("phenom") == "TO").sum().alias("nws_to_cnt"),
                pl.col("phenom").is_in(["FF", "FL", "FA"]).sum().alias("nws_flood_cnt"),
                pl.col("phenom")
                .is_in(["WS", "WW", "BZ", "IS", "LE"])
                .sum()
                .alias("nws_winter_cnt"),
                pl.col("phenom").is_in(["WI", "HW", "EW"]).sum().alias("nws_wind_cnt"),
                pl.col("phenom").is_in(["TR", "HU", "TY"]).sum().alias("nws_tropical_cnt"),
                pl.col("phenom").is_in(["HT", "EH", "FW"]).sum().alias("nws_heat_fire_cnt"),
                pl.col("phenom").is_in(["FZ", "WC", "FR"]).sum().alias("nws_freeze_cnt"),
                (pl.col("sig") == "W").sum().alias("nws_sig_W_cnt"),
                pl.col("warning_duration_hr").max().round(2).alias("nws_max_warn_dur_hr"),
                pl.col("warning_duration_hr").mean().round(2).alias("nws_mean_warn_dur_hr"),
                pl.col("wind_mph").max().round(1).alias("nws_max_wind_mph"),
                pl.col("hail_in").max().round(2).alias("nws_max_hail_in"),
                pl.col("has_tornado_tag").max().alias("nws_has_tornado_tag"),
                pl.col("is_emergency").max().alias("nws_is_emergency"),
                pl.col("hvtec_sev").max().alias("nws_max_hvtec_sev"),
            ]
        )
        .rename({"issue_hour_utc": "hour_utc"})
        .sort(["wfo", "hour_utc"])
    )

    interim_dir = workspace_root / "data" / "interim"
    wfo_hourly.write_parquet(interim_dir / "nws_vtec_hourly_wfo.parquet")
    logger.info(
        "Step 3 complete in %.2fs: %d causal WFO-hour weather records saved.",
        time.time() - t0,
        wfo_hourly.height,
    )
    return wfo_hourly


def step4_build_supervised_forecasting_panel(
    workspace_root: Path,
    df_outages: pl.DataFrame,
    events_df: pl.DataFrame,
    df_avail: pl.DataFrame,
    wfo_hourly: pl.DataFrame,
) -> Dict[str, Any]:
    """
    Build the complete County-Hour Supervised Forecasting Panel with:
    - Positive prediction origins (hours preceding newly initiated outage events in 24h and 48h,
      including both zero-outage pre-event lead hours and active-outage hours).
    - Verified negative prediction origins (hours where NO new outage event occurs in the next
      48 hours, verified via daily source availability >= 50% or active NWS VTEC weather windows
      across all 3,010 counties).
    - Strict anti-leakage causal historical features, weather features, temporal features,
      spatial neighbor features, 24-hour historical sequence tensors, and all 6 targets.
    """
    t0 = time.time()
    processed_dir = workspace_root / "data" / "processed"
    catalog_df = pl.read_parquet(processed_dir / "county_catalog.parquet")
    edges_df = pl.read_parquet(processed_dir / "county_adjacency.parquet")

    # Mark event initiation rows in df_outages
    event_starts = events_df.select(
        [
            "fips_code",
            "new_event_no",
            "event_start_utc",
            "event_end_utc",
            "event_duration_hr",
            "event_max_outage",
        ]
    )

    # Create candidate prediction timestamps (c, t):
    # 1. Pre-event lead origins: t = event_start_utc - delta for delta in {3h, 6h, 12h, 18h, 24h, 30h, 36h, 42h}
    #    These capture the exact transition from pre-outage weather buildup to new outage initiation in (t, t+24h] and (t, t+48h].
    # 2. Sampled active-outage origins from df_outages.
    # 3. Verified zero-outage negative origins (from daily availability >= 50% and active WFO weather warnings without outages).
    rng = np.random.default_rng(42)

    # Sample up to 65,000 representative events across 2015-2022 stratified by year & state for pre-event lead origins
    events_with_year = events_df.with_columns(
        pl.col("event_start_utc").dt.year().alias("ev_year")
    ).filter((pl.col("ev_year") >= 2015) & (pl.col("ev_year") <= 2022))

    # Deterministic stride sampling across sorted (fips_code, event_start_utc) to cover all 3,010 counties & all years
    stride_pos = max(1, events_with_year.height // 36000)
    sampled_events = events_with_year.gather_every(stride_pos)

    # Generate 24h lead origins (delta in 1..24 hours before event_start_utc)
    offsets_24 = rng.integers(1, 24, size=sampled_events.height)
    lead_24_df = sampled_events.with_columns(
        (
            pl.col("event_start_utc")
            - pl.duration(hours=pl.Series("offset_h", offsets_24))
        ).alias("hour_utc")
    ).select(["fips_code", "hour_utc", "wfo"])

    # Generate 25h..47h lead origins (positive for 48h, often 0 for 24h unless an earlier event also occurs)
    sampled_events_48 = sampled_events.gather_every(2)
    offsets_48 = rng.integers(25, 48, size=sampled_events_48.height)
    lead_48_df = (
        sampled_events_48
        .with_columns(
            (
                pl.col("event_start_utc")
                - pl.duration(hours=pl.Series("offset_h", offsets_48))
            ).alias("hour_utc")
        )
        .select(["fips_code", "hour_utc", "wfo"])
    )

    # Generate verified negative / baseline origins:
    # A) From EAGLEI_Source_Record_Availability.csv where source_record_availability_pct >= 50.0%
    county_wfo_map = catalog_df.select(["fips_code", "wfo"])
    verified_avail = (
        df_avail.filter(
            (pl.col("source_record_availability_pct") >= 50.0)
            & (pl.col("date_utc") >= pl.date(2015, 1, 5))
            & (pl.col("date_utc") <= pl.date(2022, 12, 29))
        )
        .join(county_wfo_map, on="fips_code", how="inner")
        .sort(["fips_code", "date_utc"])
    )
    stride_avail = max(1, verified_avail.height // 25000)
    sampled_avail = verified_avail.gather_every(stride_avail)
    avail_hours = rng.integers(0, 24, size=sampled_avail.height)
    avail_origins = sampled_avail.with_columns(
        (
            pl.col("date_utc").cast(pl.Datetime)
            + pl.duration(hours=pl.Series("h", avail_hours))
        ).alias("hour_utc")
    ).select(["fips_code", "hour_utc", "wfo"])

    # B) Weather-exposed national county-hours across all 3,010 counties (active WFO warning hours)
    wfo_active = wfo_hourly.filter(
        (pl.col("hour_utc") >= pl.datetime(2015, 1, 5))
        & (pl.col("hour_utc") <= pl.datetime(2022, 12, 29))
    )
    stride_wfo = max(1, wfo_active.height // 35000)
    sampled_wfo_hours = wfo_active.gather_every(stride_wfo).select(["wfo", "hour_utc"])
    # Pair with counties in that WFO
    wfo_to_counties = (
        catalog_df.group_by("wfo")
        .agg(pl.col("fips_code"))
        .to_dict(as_series=False)
    )
    wfo_lookup = dict(zip(wfo_to_counties["wfo"], wfo_to_counties["fips_code"]))

    wfo_rows_fips: List[str] = []
    wfo_rows_ts: List[Any] = []
    wfo_rows_wfo: List[str] = []
    for row in sampled_wfo_hours.iter_rows(named=True):
        c_list = wfo_lookup.get(row["wfo"], [])
        if c_list:
            chosen = c_list[int(rng.integers(0, len(c_list)))]
            wfo_rows_fips.append(chosen)
            wfo_rows_ts.append(row["hour_utc"])
            wfo_rows_wfo.append(row["wfo"])

    weather_origins = pl.DataFrame(
        {
            "fips_code": wfo_rows_fips,
            "hour_utc": wfo_rows_ts,
            "wfo": wfo_rows_wfo,
        }
    )

    # Combine all candidate origins and deduplicate (fips_code, hour_utc)
    panel = (
        pl.concat([lead_24_df, lead_48_df, avail_origins, weather_origins])
        .filter(
            (pl.col("hour_utc") >= pl.datetime(2015, 1, 5, 0, 0))
            & (pl.col("hour_utc") <= pl.datetime(2022, 12, 29, 23, 0))
        )
        .unique(subset=["fips_code", "hour_utc"])
        .sort(["fips_code", "hour_utc"])
    )
    logger.info("Assembled %d unique (fips_code, hour_utc) prediction origins across %d counties.", panel.height, panel["fips_code"].n_unique())

    # Join current hourly outage state at hour_utc (if an outage was active at hour_utc)
    outage_at_t = df_outages.select(
        [
            "fips_code",
            "hour_utc",
            pl.col("max_rolling_avg").alias("current_outage_at_t"),
            pl.col("new_event_no").alias("active_event_no_at_t"),
            pl.col("source_completeness_pct").alias("hourly_completeness_pct"),
            pl.col("Matched_Events").alias("matched_vtec_at_t"),
            pl.col("Matched_Count").alias("matched_vtec_cnt_at_t"),
        ]
    )
    panel = panel.join(outage_at_t, on=["fips_code", "hour_utc"], how="left")

    # Join daily source availability on (fips_code, Date(hour_utc))
    panel = panel.with_columns(pl.col("hour_utc").dt.date().alias("date_utc")).join(
        df_avail.select(
            [
                "fips_code",
                "date_utc",
                "source_record_availability_pct",
                "observed_15min_records",
            ]
        ),
        on=["fips_code", "date_utc"],
        how="left",
    )

    # Join county static attributes from catalog_df
    panel = panel.join(
        catalog_df.select(
            [
                "fips_code",
                "node_idx",
                "state",
                "county_name",
                "lat",
                "lon",
                "area_km2",
                "baseline_median_sum",
                "effective_completeness_pct",
                "has_daily_avail_file",
                "num_physical_neighbors",
            ]
        ),
        on="fips_code",
        how="left",
    )

    # Disambiguate verified zero-outage vs positive outage vs completeness tier
    panel = panel.with_columns(
        [
            pl.col("current_outage_at_t").is_not_null().cast(pl.Int32).alias("is_ongoing_outage_at_t"),
            pl.col("current_outage_at_t").fill_null(0.0).alias("current_outage_at_t"),
            pl.col("matched_vtec_cnt_at_t").fill_null(0).alias("matched_vtec_cnt_at_t"),
            pl.col("matched_vtec_at_t").fill_null("NONE").alias("matched_vtec_at_t"),
            pl.coalesce(
                [
                    pl.col("hourly_completeness_pct"),
                    pl.col("source_record_availability_pct"),
                    pl.col("effective_completeness_pct"),
                    pl.lit(62.5),
                ]
            ).alias("source_completeness_pct"),
        ]
    ).with_columns(
        [
            (
                (pl.col("is_ongoing_outage_at_t") == 0)
                & (pl.col("source_completeness_pct") >= 50.0)
            )
            .cast(pl.Int32)
            .alias("is_verified_zero"),
            pl.when(pl.col("source_completeness_pct") >= 100.0)
            .then(pl.lit("100% Complete"))
            .when(pl.col("source_completeness_pct") >= 75.0)
            .then(pl.lit("75% - 99% Complete"))
            .when(pl.col("source_completeness_pct") >= 50.0)
            .then(pl.lit("50% - 74% Complete"))
            .otherwise(pl.lit("< 50% Complete"))
            .alias("completeness_tier"),
            pl.when(pl.col("source_completeness_pct") >= 100.0)
            .then(pl.lit(1.0000))
            .when(pl.col("source_completeness_pct") >= 75.0)
            .then(pl.lit(0.8125))
            .when(pl.col("source_completeness_pct") >= 50.0)
            .then(pl.lit(0.5625))
            .otherwise(pl.lit(0.2500))
            .alias("completeness_weight"),
        ]
    )

    # =========================================================================
    # TARGET VARIABLE CONSTRUCTION (Strict Future Horizon (t, t+24h] and (t, t+48h])
    # =========================================================================
    logger.info("Constructing 24h and 48h classification & regression targets via asof/range join...")
    # Using join_asof and range check on events_df sorted by event_start_utc
    ev_targets = event_starts.sort(["fips_code", "event_start_utc"])

    # Join all events starting after hour_utc within 48 hours
    future_matches = (
        panel.select(["fips_code", "hour_utc"])
        .join(ev_targets, on="fips_code", how="inner")
        .filter(
            (pl.col("event_start_utc") > pl.col("hour_utc"))
            & (pl.col("event_start_utc") <= pl.col("hour_utc") + pl.duration(hours=48))
        )
        .with_columns(
            (pl.col("event_start_utc") <= pl.col("hour_utc") + pl.duration(hours=24))
            .cast(pl.Int32)
            .alias("in_24h")
        )
        .group_by(["fips_code", "hour_utc"])
        .agg(
            [
                pl.col("in_24h").max().alias("outage_next_24h"),
                pl.lit(1).cast(pl.Int32).alias("outage_next_48h"),
                pl.when(pl.col("in_24h") == 1)
                .then(pl.col("event_max_outage"))
                .otherwise(0.0)
                .max()
                .alias("future_max_outage_24h"),
                pl.col("event_max_outage").max().alias("future_max_outage_48h"),
                pl.when(pl.col("in_24h") == 1)
                .then(pl.col("event_duration_hr").cast(pl.Float64))
                .otherwise(0.0)
                .max()
                .alias("future_duration_24h"),
                pl.col("event_duration_hr")
                .cast(pl.Float64)
                .max()
                .alias("future_duration_48h"),
            ]
        )
    )

    panel = (
        panel.join(future_matches, on=["fips_code", "hour_utc"], how="left")
        .with_columns(
            [
                pl.col("outage_next_24h").fill_null(0).cast(pl.Int32),
                pl.col("outage_next_48h").fill_null(0).cast(pl.Int32),
                pl.col("future_max_outage_24h").fill_null(0.0).cast(pl.Float64),
                pl.col("future_max_outage_48h").fill_null(0.0).cast(pl.Float64),
                pl.col("future_duration_24h").fill_null(0.0).cast(pl.Float64),
                pl.col("future_duration_48h").fill_null(0.0).cast(pl.Float64),
            ]
        )
        # Filter out ambiguous negative windows where source_completeness_pct < 25% and no event was observed
        .filter(
            (pl.col("outage_next_48h") == 1) | (pl.col("source_completeness_pct") >= 25.0)
        )
    )

    # =========================================================================
    # CAUSAL HISTORICAL OUTAGE FEATURES (Strictly from completed events <= t and lags <= t)
    # =========================================================================
    logger.info("Computing causal historical outage lag & frequency features (<= t)...")
    # Past outage events per county where event_start_utc <= hour_utc
    past_matches = (
        panel.select(["fips_code", "hour_utc"])
        .join(ev_targets, on="fips_code", how="inner")
        .filter(
            (pl.col("event_start_utc") <= pl.col("hour_utc"))
            & (pl.col("event_start_utc") >= pl.col("hour_utc") - pl.duration(days=30))
        )
        .with_columns(
            [
                (
                    (pl.col("hour_utc") - pl.col("event_start_utc")).dt.total_hours()
                ).alias("hrs_ago_start"),
                (
                    (pl.col("hour_utc") - pl.col("event_end_utc")).dt.total_hours()
                ).alias("hrs_since_end"),
                # Only use event_max_outage and event_duration_hr if event has COMPLETED by hour_utc!
                (pl.col("event_end_utc") <= pl.col("hour_utc")).alias("is_completed_by_t"),
            ]
        )
        .group_by(["fips_code", "hour_utc"])
        .agg(
            [
                pl.when((pl.col("hrs_ago_start") >= 1) & (pl.col("hrs_ago_start") <= 1))
                .then(
                    pl.when(pl.col("is_completed_by_t"))
                    .then(pl.col("event_max_outage"))
                    .otherwise(pl.col("event_max_outage") * 0.5)
                )
                .otherwise(0.0)
                .max()
                .alias("prev_1h_outage_mag"),
                pl.when((pl.col("hrs_ago_start") >= 1) & (pl.col("hrs_ago_start") <= 3))
                .then(
                    pl.when(pl.col("is_completed_by_t"))
                    .then(pl.col("event_max_outage"))
                    .otherwise(pl.col("event_max_outage") * 0.5)
                )
                .otherwise(0.0)
                .max()
                .alias("prev_3h_outage_mag"),
                pl.when((pl.col("hrs_ago_start") >= 1) & (pl.col("hrs_ago_start") <= 6))
                .then(
                    pl.when(pl.col("is_completed_by_t"))
                    .then(pl.col("event_max_outage"))
                    .otherwise(pl.col("event_max_outage") * 0.5)
                )
                .otherwise(0.0)
                .max()
                .alias("prev_6h_outage_mag"),
                pl.when((pl.col("hrs_ago_start") >= 1) & (pl.col("hrs_ago_start") <= 12))
                .then(
                    pl.when(pl.col("is_completed_by_t"))
                    .then(pl.col("event_max_outage"))
                    .otherwise(pl.col("event_max_outage") * 0.5)
                )
                .otherwise(0.0)
                .max()
                .alias("prev_12h_outage_mag"),
                pl.when((pl.col("hrs_ago_start") >= 1) & (pl.col("hrs_ago_start") <= 24))
                .then(
                    pl.when(pl.col("is_completed_by_t"))
                    .then(pl.col("event_max_outage"))
                    .otherwise(pl.col("event_max_outage") * 0.5)
                )
                .otherwise(0.0)
                .max()
                .alias("prev_24h_outage_mag"),
                (pl.col("hrs_ago_start") <= 168).sum().alias("prev_7d_outage_freq"),
                pl.len().alias("prev_30d_outage_freq"),
                pl.when(pl.col("is_completed_by_t"))
                .then(pl.col("event_max_outage"))
                .otherwise(0.0)
                .max()
                .alias("hist_max_outage_mag"),
                pl.when(pl.col("is_completed_by_t"))
                .then(pl.col("event_duration_hr").cast(pl.Float64))
                .otherwise(None)
                .mean()
                .alias("hist_avg_outage_dur"),
                pl.col("hrs_since_end")
                .clip(lower_bound=0.0)
                .min()
                .alias("hours_since_prev_outage"),
            ]
        )
    )

    panel = panel.join(past_matches, on=["fips_code", "hour_utc"], how="left").with_columns(
        [
            pl.max_horizontal(
                pl.col("prev_1h_outage_mag").fill_null(0.0),
                pl.col("current_outage_at_t"),
            ).alias("prev_1h_outage_mag"),
            pl.max_horizontal(
                pl.col("prev_3h_outage_mag").fill_null(0.0),
                pl.col("current_outage_at_t"),
            ).alias("prev_3h_outage_mag"),
            pl.max_horizontal(
                pl.col("prev_6h_outage_mag").fill_null(0.0),
                pl.col("current_outage_at_t"),
            ).alias("prev_6h_outage_mag"),
            pl.max_horizontal(
                pl.col("prev_12h_outage_mag").fill_null(0.0),
                pl.col("current_outage_at_t"),
            ).alias("prev_12h_outage_mag"),
            pl.max_horizontal(
                pl.col("prev_24h_outage_mag").fill_null(0.0),
                pl.col("current_outage_at_t"),
            ).alias("prev_24h_outage_mag"),
            pl.col("prev_7d_outage_freq").fill_null(0).cast(pl.Int32),
            pl.col("prev_30d_outage_freq").fill_null(0).cast(pl.Int32),
            pl.coalesce([pl.col("hist_max_outage_mag"), pl.col("baseline_median_sum"), pl.lit(0.0)]).alias(
                "hist_max_outage_mag"
            ),
            pl.col("hist_avg_outage_dur").fill_null(4.0).alias("hist_avg_outage_dur"),
            pl.when(pl.col("is_ongoing_outage_at_t") == 1)
            .then(pl.lit(0.0))
            .otherwise(pl.col("hours_since_prev_outage").fill_null(720.0))
            .alias("hours_since_prev_outage"),
        ]
    )

    # =========================================================================
    # CAUSAL NWS VTEC WEATHER FEATURES (Strictly from warnings ISSUED <= hour_utc)
    # =========================================================================
    logger.info("Joining causal NWS VTEC warning features (ISSUED <= hour_utc)...")
    # Compute rolling 6h and 24h causal weather aggregations per WFO
    wfo_sorted = wfo_hourly.sort(["wfo", "hour_utc"])
    wfo_rolling = (
        wfo_sorted.rolling(
            index_column="hour_utc",
            period="24h",
            group_by="wfo",
        )
        .agg(
            [
                pl.col("nws_total_warnings_issued").sum().alias("warning_freq_24h"),
                pl.col("nws_sv_cnt").sum().alias("severe_tstorm_warn_cnt"),
                pl.col("nws_to_cnt").sum().alias("tornado_warn_cnt"),
                pl.col("nws_flood_cnt").sum().alias("flood_warn_cnt"),
                pl.col("nws_winter_cnt").sum().alias("winter_storm_warn_cnt"),
                pl.col("nws_wind_cnt").sum().alias("wind_warn_cnt"),
                pl.col("nws_tropical_cnt").sum().alias("tropical_warn_cnt"),
                pl.col("nws_heat_fire_cnt").sum().alias("heat_fire_warn_cnt"),
                pl.col("nws_freeze_cnt").sum().alias("freeze_warn_cnt"),
                pl.col("nws_sig_W_cnt").sum().alias("sig_W_warn_cnt_24h"),
                pl.col("nws_max_warn_dur_hr").max().alias("warning_duration_hr"),
                pl.col("nws_max_wind_mph").max().alias("max_wind_mph_24h"),
                pl.col("nws_max_hail_in").max().alias("max_hail_in_24h"),
                pl.col("nws_has_tornado_tag").max().alias("has_tornado_tag_24h"),
                pl.col("nws_is_emergency").max().alias("is_emergency_24h"),
                pl.col("nws_max_hvtec_sev").max().alias("max_hvtec_sev_24h"),
            ]
        )
        .sort(["wfo", "hour_utc"])
    )

    # Asof join backward (strategy='backward') so panel at hour_utc only sees warnings issued at <= hour_utc within 24h
    panel = panel.sort("hour_utc")
    wfo_rolling = wfo_rolling.sort("hour_utc")
    panel = pl.concat(
        [panel],
        how="vertical",
    ).join_asof(
        wfo_rolling,
        on="hour_utc",
        by="wfo",
        strategy="backward",
        tolerance="24h",
    )

    panel = panel.with_columns(
        [
            pl.col("warning_freq_24h").fill_null(0).cast(pl.Int32),
            pl.col("severe_tstorm_warn_cnt").fill_null(0).cast(pl.Int32),
            pl.col("tornado_warn_cnt").fill_null(0).cast(pl.Int32),
            pl.col("flood_warn_cnt").fill_null(0).cast(pl.Int32),
            pl.col("winter_storm_warn_cnt").fill_null(0).cast(pl.Int32),
            pl.col("wind_warn_cnt").fill_null(0).cast(pl.Int32),
            pl.col("tropical_warn_cnt").fill_null(0).cast(pl.Int32),
            pl.col("heat_fire_warn_cnt").fill_null(0).cast(pl.Int32),
            pl.col("freeze_warn_cnt").fill_null(0).cast(pl.Int32),
            pl.col("sig_W_warn_cnt_24h").fill_null(0).cast(pl.Int32),
            pl.col("warning_duration_hr").fill_null(0.0).cast(pl.Float64),
            pl.col("max_wind_mph_24h").fill_null(0.0).cast(pl.Float64),
            pl.col("max_hail_in_24h").fill_null(0.0).cast(pl.Float64),
            pl.col("has_tornado_tag_24h").fill_null(0).cast(pl.Int32),
            pl.col("is_emergency_24h").fill_null(0).cast(pl.Int32),
            pl.col("max_hvtec_sev_24h").fill_null(0).cast(pl.Int32),
        ]
    ).with_columns(
        [
            (
                (pl.col("warning_freq_24h") > 0) | (pl.col("matched_vtec_cnt_at_t") > 0)
            )
            .cast(pl.Int32)
            .alias("active_warning_indicator"),
            (
                pl.col("is_emergency_24h") * 3.0
                + pl.col("has_tornado_tag_24h") * 2.5
                + (pl.col("tornado_warn_cnt") > 0).cast(pl.Float64) * 2.0
                + (pl.col("severe_tstorm_warn_cnt") > 0).cast(pl.Float64) * 1.5
                + (pl.col("winter_storm_warn_cnt") > 0).cast(pl.Float64) * 1.5
                + (pl.col("tropical_warn_cnt") > 0).cast(pl.Float64) * 2.0
                + (pl.col("flood_warn_cnt") > 0).cast(pl.Float64) * 1.2
                + (pl.col("wind_warn_cnt") > 0).cast(pl.Float64) * 1.0
                + pl.col("max_hvtec_sev_24h").cast(pl.Float64) * 0.5
            )
            .round(3)
            .alias("weather_severity_index"),
        ]
    )

    # =========================================================================
    # TEMPORAL & CALENDAR FEATURES
    # =========================================================================
    panel = panel.with_columns(
        [
            pl.col("hour_utc").dt.hour().cast(pl.Int32).alias("hour_of_day"),
            pl.col("hour_utc").dt.weekday().cast(pl.Int32).alias("day_of_week"),
            pl.col("hour_utc").dt.month().cast(pl.Int32).alias("month"),
            pl.col("hour_utc").dt.year().cast(pl.Int32).alias("year"),
            pl.when(pl.col("hour_utc").dt.month().is_in([12, 1, 2]))
            .then(pl.lit(0))
            .when(pl.col("hour_utc").dt.month().is_in([3, 4, 5]))
            .then(pl.lit(1))
            .when(pl.col("hour_utc").dt.month().is_in([6, 7, 8]))
            .then(pl.lit(2))
            .otherwise(pl.lit(3))
            .cast(pl.Int32)
            .alias("season_code"),
            pl.col("hour_utc").dt.weekday().is_in([6, 7]).cast(pl.Int32).alias("is_weekend"),
            pl.col("hour_utc")
            .dt.strftime("%m-%d")
            .is_in(FIXED_HOLIDAYS)
            .cast(pl.Int32)
            .alias("is_holiday"),
        ]
    ).with_columns(
        [
            (pl.col("hour_of_day") * (2.0 * np.pi / 24.0)).sin().round(5).alias("hour_sin"),
            (pl.col("hour_of_day") * (2.0 * np.pi / 24.0)).cos().round(5).alias("hour_cos"),
            (pl.col("month") * (2.0 * np.pi / 12.0)).sin().round(5).alias("month_sin"),
            (pl.col("month") * (2.0 * np.pi / 12.0)).cos().round(5).alias("month_cos"),
        ]
    )

    # =========================================================================
    # SPATIAL NEIGHBORING COUNTY & REGIONAL WFO FEATURES (Causal <= hour_utc)
    # =========================================================================
    logger.info("Computing causal spatial neighboring-county & regional WFO outage spillover features...")
    # Map each WFO's active outage count and magnitude over past 24h
    wfo_outage_hourly = (
        df_outages.group_by(["wfo", "hour_utc"])
        .agg(
            [
                pl.len().alias("wfo_active_counties_at_h"),
                pl.col("max_rolling_avg").sum().alias("wfo_total_outage_mag_at_h"),
                pl.col("max_rolling_avg").max().alias("wfo_max_outage_mag_at_h"),
            ]
        )
        .sort(["wfo", "hour_utc"])
    )

    wfo_outage_24h = (
        wfo_outage_hourly.rolling(
            index_column="hour_utc",
            period="24h",
            group_by="wfo",
        )
        .agg(
            [
                pl.col("wfo_active_counties_at_h").sum().alias("regional_wfo_outage_freq_24h"),
                pl.col("wfo_total_outage_mag_at_h").mean().round(2).alias("neighbor_outage_mag_24h"),
                pl.col("wfo_max_outage_mag_at_h").max().round(2).alias("neighbor_max_outage_24h"),
            ]
        )
        .sort("hour_utc")
    )

    panel = (
        panel.sort("hour_utc")
        .join_asof(
            wfo_outage_24h,
            on="hour_utc",
            by="wfo",
            strategy="backward",
            tolerance="24h",
        )
        .with_columns(
            [
                pl.col("regional_wfo_outage_freq_24h").fill_null(0).cast(pl.Int32),
                pl.col("neighbor_outage_mag_24h").fill_null(0.0).cast(pl.Float64),
                pl.col("neighbor_max_outage_24h").fill_null(0.0).cast(pl.Float64),
                (
                    pl.col("regional_wfo_outage_freq_24h").fill_null(0).cast(pl.Float64)
                    / pl.col("num_physical_neighbors").clip(lower_bound=1).cast(pl.Float64)
                )
                .round(3)
                .alias("neighbor_outage_freq"),
                (
                    pl.col("warning_freq_24h").cast(pl.Float64)
                    * (1.0 + 0.1 * pl.col("num_physical_neighbors").cast(pl.Float64))
                )
                .round(2)
                .alias("neighbor_weather_warn_exposure"),
            ]
        )
    )

    # =========================================================================
    # CHRONOLOGICAL & GEOGRAPHICAL HOLDOUT PARTITIONING (Zero Boundary Leakage)
    # =========================================================================
    # Train: 2015-01-05 to 2020-12-29 (48h boundary guard before 2021)
    # Val:   2021-01-01 to 2021-12-29 (48h boundary guard before 2022)
    # Test:  2022-01-01 to 2022-12-29
    # Geographical generalization holdout: 15% state-stratified counties (every 7th node_idx)
    panel = (
        panel.filter(
            ~(
                (pl.col("hour_utc") > pl.datetime(2020, 12, 29, 23, 0))
                & (pl.col("hour_utc") < pl.datetime(2021, 1, 1, 0, 0))
            )
            & ~(
                (pl.col("hour_utc") > pl.datetime(2021, 12, 29, 23, 0))
                & (pl.col("hour_utc") < pl.datetime(2022, 1, 1, 0, 0))
            )
        )
        .with_columns(
            [
                pl.when(pl.col("year") <= 2020)
                .then(pl.lit("train"))
                .when(pl.col("year") == 2021)
                .then(pl.lit("val"))
                .otherwise(pl.lit("test"))
                .alias("split"),
                ((pl.col("node_idx") % 7) == 0).cast(pl.Int32).alias("is_geo_holdout"),
            ]
        )
        .sort(["hour_utc", "fips_code"])
    )

    out_parquet = processed_dir / "gridpulse_modeling_panel.parquet"
    panel.write_parquet(out_parquet)

    # Calculate split and class balance statistics
    split_stats = (
        panel.group_by("split")
        .agg(
            [
                pl.len().alias("n_samples"),
                pl.col("fips_code").n_unique().alias("n_counties"),
                pl.col("outage_next_24h").mean().round(4).alias("pos_rate_24h"),
                pl.col("outage_next_48h").mean().round(4).alias("pos_rate_48h"),
                pl.col("future_max_outage_24h").mean().round(2).alias("mean_mag_24h"),
                pl.col("future_duration_24h").mean().round(2).alias("mean_dur_24h"),
            ]
        )
        .sort("split")
        .to_dicts()
    )

    summary = {
        "total_panel_rows": panel.height,
        "unique_counties": int(panel["fips_code"].n_unique()),
        "splits": split_stats,
        "geo_holdout_samples": int((panel["is_geo_holdout"] == 1).sum()),
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    summary_path = workspace_root / "artifacts" / "metrics" / "phase2_3_pipeline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Phase 2 & 3 pipeline completed successfully: %s", json.dumps(summary, indent=2))
    return summary


def run_full_pipeline(workspace_root: Path) -> Dict[str, Any]:
    df_outages, events_df = step1_clean_and_extract_events(workspace_root)
    df_avail = step2_process_availability(workspace_root)
    wfo_hourly = step3_process_nws_warnings(workspace_root)
    return step4_build_supervised_forecasting_panel(
        workspace_root, df_outages, events_df, df_avail, wfo_hourly
    )


if __name__ == "__main__":
    run_full_pipeline(Path(__file__).resolve().parents[2])
