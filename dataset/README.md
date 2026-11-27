# GridPulse Raw Datasets

Large raw CSV files and shapefiles (~1.2 GB total) are excluded from Git tracking via `.gitignore` to stay within GitHub's 100 MB per-file limit.

> **Note:** You do **not** need these raw files to run the GridPulse FastAPI backend, the React interactive US county map dashboard, or the `pytest` test suite. Pre-computed processed artifacts (`data/processed/`), model evaluation reports (`artifacts/metrics/`), diagnostic plots (`artifacts/plots/`), and trained checkpoints (`artifacts/checkpoints/`) are already included in this repository.

## Required Files to Re-Run Full Preprocessing (`ml/preprocessing/` or `spark-scala/`)

Place the following files inside `dataset/` if you want to reproduce the end-to-end big data ETL pipeline from raw sources:

| File / Folder | Approx. Size | Description | Upstream Source |
| :--- | :---: | :--- | :--- |
| `Eagle_I_US_2024_with_VTEC_Updated.csv` | ~350 MB | 3.57M county-hourly power outage records (2015–2023) linked with NWS VTEC codes | DOE / ORNL [EAGLE-I Power Outage Data](https://figshare.com/articles/dataset/EAGLE-I_Power_Outage_Data_2014-2022/24237376) |
| `EAGLEI_Source_Record_Availability.csv` | ~31 MB | 1.05M daily 15-minute telemetry completeness records | DOE / ORNL EAGLE-I Telemetry Audit |
| `Missing_Data_Sensitivity_Summary.csv` | 232 B | *(Tracked in Git)* 4 empirical completeness sensitivity tiers used for loss weighting | Derived from EAGLE-I completeness audit |
| `NWS_WARNINGS_COMBINED_data_Updated.csv` | ~794 MB | 4.15M NOAA NWS VTEC severe weather warnings & polygons (2015–2024) | Iowa Environmental Mesonet (IEM) [NWS Watch/Warning/Advisory Archives](https://mesonet.agron.iastate.edu/request/gis/watchwarn.phtml) |
| `cb_2022_us_county_500k/` | ~17 MB | US Census 2022 500k Cartographic Boundary County Shapefile (`.shp`, `.dbf`, `.prj`, `.shx`) | US Census Bureau [Cartographic Boundary Files](https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.html) |

## Expected Directory Layout

```text
dataset/
├── Eagle_I_US_2024_with_VTEC_Updated.csv
├── EAGLEI_Source_Record_Availability.csv
├── Missing_Data_Sensitivity_Summary.csv
├── NWS_WARNINGS_COMBINED_data_Updated.csv
└── cb_2022_us_county_500k/
    ├── cb_2022_us_county_500k.cpg
    ├── cb_2022_us_county_500k.dbf
    ├── cb_2022_us_county_500k.prj
    ├── cb_2022_us_county_500k.shp
    └── cb_2022_us_county_500k.shx
```

Once placed, re-run the preprocessing and training pipeline from the repository root:

```bash
python ml/graph/build_county_graph.py
python ml/preprocessing/build_dataset_pipeline.py
python ml/training/train_and_evaluate_all.py
python ml/evaluation/generate_plots.py
```
