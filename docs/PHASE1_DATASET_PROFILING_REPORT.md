# GridPulse — Phase 1 Dataset Profiling Report

## 1. Executive Summary of Audited Datasets

| Dataset Filename | Size (Bytes) | Rows | Columns | Actual Timestamp Coverage (UTC) | Unique Counties / Keys | Status & Key Findings |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Eagle_I_US_2024_with_VTEC_Updated.csv` | 366,933,304 (~350 MB) | 3,572,394 | 16 | `2015-01-02T03:00:00Z` to `2023-01-03T01:00:00Z` | 3,010 FIPS across 49 states; 115 WFOs; 1,374,112 `(fips_code, new_event_no)` events | Zero nulls, zero duplicate `(fips_code, Hour)` pairs. Covers **2015–2022** full years (plus 1,644 rows on Jan 1–3, 2023). Contains active outage hours matched to VTEC warnings (`Matched_Count >= 1`). |
| `EAGLEI_Source_Record_Availability.csv` | 32,427,674 (~30.9 MB) | 1,048,575 | 6 | `2015-01-01` to `2024-12-31` (Daily) | 288 FIPS (`1001` to `12033` across AL, AR, CA, CO, CT, DC, FL) | Exactly `1,048,575` data rows (`1,048,576` lines with header), truncated upstream at the Microsoft Excel row limit. Provides daily 15-min observation counts (`0..96`) for 288 counties. |
| `Missing_Data_Sensitivity_Summary.csv` | 232 | 4 | 4 | N/A (Summary Table) | 4 Completeness Tiers | Aggregates 91,522,025 county-hour observations across 4 source-completeness tiers (`100%`, `75%–99%`, `50%–74%`, `<50%`). |
| `NWS_WARNINGS_COMBINED_data_Updated.csv` | 832,283,249 (~793.7 MB) | 4,152,437 | 24 | `ISSUED`: `2015-01-01 00:13:00Z` to `2024-12-31 23:55:00Z` | 125 WFOs; 59 VTEC `PHENOM`; 5 `SIG` levels; 2 `GTYPE` (`C`, `P`) | Mixed timestamp formats (`YYYY-MM-DD HH:MM` in 2015–2022; `M/D/YYYY H:MM` in 2023–2024). Literal `"None"` strings used for missing optional attributes. |
| **US County Boundary Shapefile (`.shp`)** | *Missing locally* | — | — | — | Contiguous US Counties | Not present in workspace directory; automated acquisition of US Census Cartographic Boundary Shapefile (`cb_2022_us_county_500k.shp`) is planned before Phase 3 graph construction. |

---

## 2. Detailed Schema and Distribution Audit

### 2.1 Primary Outage Dataset (`Eagle_I_US_2024_with_VTEC_Updated.csv`)
- **Row Count**: `3,572,394` rows (`0` exact duplicates, `0` duplicate `(fips_code, Hour)` pairs).
- **Columns & Inferred Types**:
  - `fips_code` (`Int64`): 5-digit county FIPS (stored as integer without leading zero for states `01`–`09`, e.g., `1001` = `"01001"` Autauga County, AL). Must be standardized to zero-padded 5-character string (`LPAD(CAST(fips_code AS STRING), 5, '0')`).
  - `Hour` (`String` -> `Timestamp UTC`): ISO-8601 UTC hourly timestamp (`YYYY-MM-DDTHH:MM:SSZ`).
  - `max_rolling_avg` (`Float64`): Hourly outage magnitude (customers without power). Min = `0.0625`, Median = `4.375`, Mean = `284.39`, 95th percentile = `614.25`, Max = `840,141.875`.
  - `state` (`String`): State name (49 unique states/territories).
  - `county` (`String`): County name (1,760 unique names; 3,010 unique `fips_code`).
  - `median_sum` (`Float64`): County baseline median outage metric. Min = `0.3125`, Median = `8.875`, Mean = `23.88`, Max = `2,199.0625`.
  - `new_event_no` (`Int64`): Event identifier. Together with `fips_code`, `(fips_code, new_event_no)` uniquely identifies `1,374,112` distinct county-level outage events.
  - `evDur_Hr` (`Int64`): Total duration (in hours) of the parent outage event `(fips_code, new_event_no)`. Constant (`100.0%`) across all rows belonging to the same `(fips_code, new_event_no)`. Min = `1`, Median = `7`, Mean = `18.35`, 95th percentile = `50`, Max = `3,133`.
  - `evDur_day` (`Int64`): Total duration in days of the parent outage event.
  - `Max_outage` (`Float64`): Peak outage magnitude reached over the entire lifetime of `(fips_code, new_event_no)`. Constant (`100.0%`) across all rows belonging to the same `(fips_code, new_event_no)`. Min = `0.0625`, Median = `11.125`, Mean = `840.24`, 95th percentile = `2,080.875`, Max = `934,675.0`.
  - `source_completeness_pct` (`Float64`): Hourly source completeness percentage (`6.25%` to `100.0%`, median `62.5%`, mean `62.01%`).
  - `event_mean_completeness_pct` (`Float64`): Event-level mean completeness percentage (`6.25%` to `100.0%`, mean `63.84%`).
  - `event_min_completeness_pct` (`Float64`): Event-level minimum completeness percentage (`6.25%` to `100.0%`, mean `34.02%`).
  - `WFO` (`String`): 3-letter NWS Weather Forecast Office code (115 unique WFOs).
  - `Matched_Events` (`String`): Semicolon-delimited VTEC phenomenon codes active during that hour (top categories: `SV` [1,476,827], `HT` [409,974], `WI` [344,684], `WW` [268,955], `SV; TO` [200,934], `FW` [137,494], `TR` [89,214], `TO` [85,853], `FZ` [80,921], `WC` [65,537]).
  - `Matched_Count` (`Int64`): Count of distinct matched VTEC phenomena (`1` to `5`, mean `1.146`).

#### Yearly Outage Coverage Breakdown (`Eagle_I_US_2024_with_VTEC_Updated.csv`)
| Year | Outage-Hour Rows | Unique Counties (`fips_code`) | Mean Hourly Outage (`max_rolling_avg`) | Peak Event Outage (`Max_outage`) | Mean Event Duration (`evDur_Hr`) | Mean Source Completeness (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2015** | 290,964 | 2,428 | 132.29 | 109,848.63 | 12.44 | 57.67% |
| **2016** | 305,078 | 2,340 | 131.70 | 239,367.50 | 12.81 | 58.57% |
| **2017** | 354,540 | 2,635 | 383.78 | 934,675.00 | 17.02 | 61.13% |
| **2018** | 470,789 | 2,733 | 166.36 | 145,744.81 | 13.29 | 60.33% |
| **2019** | 547,431 | 2,878 | 139.21 | 300,221.00 | 19.33 | 62.98% |
| **2020** | 517,024 | 2,974 | 297.86 | 277,922.00 | 20.68 | 64.04% |
| **2021** | 524,116 | 2,930 | 765.49 | 359,049.31 | 33.35 | 64.82% |
| **2022** | 560,808 | 2,956 | 158.76 | 447,790.31 | 12.40 | 62.61% |
| **2023** *(Jan 1–3 only)* | 1,644 | 116 | 1,483.43 | 145,506.00 | 25.44 | 71.67% |

---

### 2.2 Source Record Availability (`EAGLEI_Source_Record_Availability.csv`)
- **Row Count**: `1,048,575` rows (0 nulls).
- **Columns**: `fips_code` (`Int64`), `Date` (`String` in `M/D/YYYY`), `expected_15min_records` (`Int64`, always `96`), `observed_15min_records` (`Int64`, `0..96`), `missing_15min_records` (`Int64`, `0..96`), `source_record_availability_pct` (`Float64`, `0.0..100.0`).
- **Critical Finding — Upstream 1,048,576-Row Excel Truncation**:
  - The file has `1,048,575` data rows + 1 header row = `1,048,576` lines.
  - Because `287 counties * 3,653 days (2015–2024) = 1,048,411` rows, the export cut off inside FIPS `12033` (Escambia County, FL), covering **288 unique counties** across 7 states (`AR: 75`, `AL: 66`, `CA: 58`, `CO: 52`, `FL: 16`, `CT: 8`, `DC: 1`), of which 276 overlap with `Eagle_I_US_2024_with_VTEC_Updated.csv`.

---

### 2.3 Missing Data Sensitivity Summary (`Missing_Data_Sensitivity_Summary.csv`)
| Completeness Tier | Total Observations | Median Absolute Difference | Median Relative Difference (%) |
| :--- | :---: | :---: | :---: |
| `100% Complete` | 27,010,031 | 0.0000 | 0.00% |
| `75% - 99% Complete` | 11,776,430 | 1.1339 | 18.75% |
| `50% - 74% Complete` | 14,711,002 | 2.0000 | 43.75% |
| `< 50% Complete` | 38,024,562 | 2.2500 | 75.00% |

---

### 2.4 NWS VTEC Warnings Dataset (`NWS_WARNINGS_COMBINED_data_Updated.csv`)
- **Row Count**: `4,152,437` rows across `24` columns.
- **Temporal Coverage**: `2015-01-01 00:13:00` to `2024-12-31 23:55:00` (~364k–470k warnings per year).
- **Timestamp Format Heterogeneity**:
  - 2015–2022 rows use ISO-like `"YYYY-MM-DD HH:MM"`.
  - 2023–2024 rows use US slash format `"M/D/YYYY H:MM"`.
- **Spatial Mapping (`GTYPE`, `NWS_UGC`, `WFO`)**:
  - `GTYPE = 'C'` (`3,682,148` rows): Contains `NWS_UGC` codes, split between County UGCs (`1,289,088` rows formatted `<StateAbbr>C<3-digit-county-FIPS>`, e.g., `INC021` -> Indiana FIPS `18021`) and Forecast Zone UGCs (`2,393,060` rows formatted `<StateAbbr>Z<3-digit-zone>`).
  - `GTYPE = 'P'` (`470,289` rows): Storm-based polygon warnings where `NWS_UGC` is empty/null, linked via `WFO`, `POLYBEGIN`, `POLYEND`, `AREA_KM2`, and severity tags (`WINDTAG`, `HAILTAG`, `TORNADOTAG`, `DAMAGETAG`).
