# GridPulse: Spatiotemporal, Weather-Aware Power Outage Forecasting and Regional Reliability Assessment

[![CI](https://github.com/jahnavi-1019/gridpulse/actions/workflows/ci.yml/badge.svg)](https://github.com/jahnavi-1019/gridpulse/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](backend/app/main.py)
[![React 18 + TypeScript](https://img.shields.io/badge/React%2018-TypeScript-61DAFB?logo=react&logoColor=black)](frontend/package.json)
[![Apache Spark 3.5](https://img.shields.io/badge/Apache%20Spark-3.5-E25A1C?logo=apachespark&logoColor=white)](spark-scala/build.sbt)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**GridPulse** is an end-to-end, research-grade big data analytics and spatiotemporal machine learning system that forecasts county-level power outage risks across **3,010 contiguous US counties** for the **next 24 hours** and **next 48 hours**. It integrates historical DOE/ORNL EAGLE-I outage records (`3.57M` county-hours), daily 15-minute telemetry completeness (`1.05M` county-days), NOAA NWS VTEC severe weather warnings (`4.15M` warning records), and US Census county boundary contiguity graphs (`26,185` spatial edges).

---

## 1. Key Forecasting Objectives & Capabilities

For every US county (`fips_code`) and prediction timestamp $t$ (UTC), GridPulse predicts:
1. **24-Hour & 48-Hour Outage Occurrence (`outage_next_24h`, `outage_next_48h`)**: Binary classification + Isotonic-calibrated probabilities $\hat{p}_{24}, \hat{p}_{48} \in [0, 1]$ with monotonic horizon guarantees ($\hat{p}_{48} \ge \hat{p}_{24}$).
2. **24-Hour & 48-Hour Expected Outage Magnitude (`future_max_outage_24h`, `future_max_outage_48h`)**: Expected peak affected meters via Two-Stage Hurdle coupling + **90% Split-Conformal Prediction Intervals** $[P_{10}, P_{90}]$.
3. **24-Hour & 48-Hour Expected Outage Duration (`future_duration_24h`, `future_duration_48h`)**: Expected event duration in hours + **90% Split-Conformal Prediction Intervals** $[P_{10}, P_{90}]$.
4. **Severe Outage Risk & Spatiotemporal Regional Cascade Risk**: Quantifies severe event likelihood and cross-border spillover from physically adjacent counties (Queen-contiguity) and shared NWS Weather Forecast Office (`WFO`) corridors.

---

## 2. System Architecture

```mermaid
flowchart TD
    subgraph T1["Tier 1: Multi-Modal Big Data Ingestion (8.77M Records)"]
        direction LR
        D1["ORNL Availability Ground Truth\n(1.05M 15-Minute Sensor Rows)"]
        D2["DOE EAGLE-I Outages\n(3.57M County-Hourly Rows)"]
        D3["NOAA NWS VTEC Hazards\n(4.15M Storm Advisory Polygons)"]
        D4["US Census TIGER Cartography\n(3,010 Contiguous US Counties)"]
    end

    subgraph T2["Tier 2: Apache Spark Causal Lakehouse (PySpark / Scala Spark 3.5)"]
        direction TB
        S1["Schema Validation & Type Enforcement\n(PySpark / Scala Spark 3.5 + Polars)"]
        S2["Two-Stage Spatial Indexing Pipeline\n(STRtree Bounding Box -> Exact Shapely Point-in-Polygon)"]
        S3["Stateful Event Boundary Detection\n(Masking Ongoing Events at Origin t; Negative Controls)"]
        S4["Columnar Snappy-Parquet Lakehouse\n(Interim & Processed Parquet | Chronological + Geo Splits)"]
        S1 --> S2 --> S3 --> S4
    end

    subgraph T3["Tier 3: Spatiotemporal Graph & Tensor Construction"]
        direction LR
        G1["Dual-Topology Spatial Graph\n(3,010 Nodes | 26,185 Edges: Queen-Contiguity + Intra-WFO)"]
        G2["24h Causal Lookback Tensors\n(53-Feature Matrix + 12-Step Outage & Weather Sequences)"]
        G3["Completeness Reliability Weighting Engine\n(w in {1.00, 0.8125, 0.5625, 0.25} via Sensitivity Tiers)"]
    end

    subgraph T4["Tier 4: Deep Learning, Conformal Inference & Serving"]
        direction TB
        M1["Six-Model Benchmarking Suite\n- Model 1: XGBoost + LSTM\n- Model 2: LightGBM + Dilated Causal TCN\n- Model 3: Multi-Scale CNN + BiLSTM + Attention\n- Model 4: Spatial GraphSAGE/GCN + GRU\n- Model 5: ST-GNN GATv2 + TFT (Best)\n- Model 6: Weather-Aware CNN + BiLSTM + GNN"]
        M2["Completeness-Weighted Multi-Task Hurdle Loss\n(Occurrence BCE + Monotonicity Penalty + Log1p Huber)"]
        M3["Split-Conformal Inference & Calibration Engine\n(Isotonic Calibration + 90% Prediction Intervals [P10, P90])"]
        M4["Production Serving & Operations\n(FastAPI REST API + React 18 Interactive US County Map)"]
        M1 --> M2 --> M3 --> M4
    end

    D1 --> S1
    D2 --> S1
    D3 --> S1
    D4 --> S1

    S4 --> G1
    S4 --> G2
    S4 --> G3

    G1 --> M1
    G2 --> M1
    G3 --> M2
```

---

## 3. Six Genuine Hybrid Machine Learning Architectures

| Model ID | Architecture Name | Spatial / Structured Branch | Temporal Sequence Branch | Fusion & Multi-Task Mechanism | Overall Accuracy | Overall ROC-AUC | Composite Score |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| `model_1_xgboost_lstm` | **Model 1: XGBoost + LSTM** | Multi-task GPU/Hist `XGBoost` on 53 engineered lag, weather, calendar & neighbor features | 2-Layer PyTorch `LSTM` sequence encoder (60,454 params) | Out-of-fold Logistic/Ridge stacking meta-learner + Hurdle calibration | **78.47%** | **0.8647** | **0.6945** |
| `model_2_lightgbm_tcn` | **Model 2: LightGBM + Dilated Causal TCN** | Leaf-wise histogram `LightGBM` with completeness sample weights | Causal left-padded dilated `1D-TCN` ($d \in \{1,2,4\}$, weight norm, residual blocks) | Trainable gated residual fusion layer + Hurdle calibration | **78.36%** | **0.8652** | **0.6952** |
| `model_3_cnn_bilstm_attention` | **Model 3: Multi-Scale CNN + BiLSTM + Attention** | Parallel 1D Convolutional filter bank ($k \in \{3,5,7\}$) + tabular encoder | 2-Layer Bidirectional `LSTM` + Multi-Head Additive Temporal Attention | Joint attended context trunk with 6 monotonic multi-horizon heads | **76.01%** | **0.8363** | **0.6705** |
| `model_4_gnn_gru` | **Model 4: Graph Neural Network (GNN) + GRU** | PyTorch Geometric `SAGEConv` + `GCNConv` over the 3,010-node US County Queen-Contiguity + WFO Graph | 2-Layer Gated Recurrent Unit (`GRU`) conditioned on county graph embeddings | Spatiotemporal node state fusion + 6 multi-horizon heads | **78.72%** | **0.8652** | **0.6948** |
| `model_5_stgnn_tft` | **Model 5: Spatiotemporal GNN + Temporal Fusion Transformer (ST-GNN + TFT)** | PyTorch Geometric `GATv2Conv` + learned Self-Adaptive Adjacency Matrix | TFT Variable Selection Networks (`VSN`), Gated Residual Networks (`GRN`), Static Enrichment, and Interpretable Multi-Head Self-Attention | Multi-horizon point & quantile ($P_{10}, P_{50}, P_{90}$) forecasting heads | **78.67%** | **0.8659** | **0.6966** (Best) |
| `model_6_weather_aware_hybrid` | **Model 6: Weather-Aware CNN + BiLSTM + GNN + Cross-Modal Attention** | Modality-specific Outage `CNN+BiLSTM` + Weather VTEC `CNN+BiLSTM` + PyG `SAGEConv/GCNConv` Spatial Branch | Multi-Head Cross-Modal Attention (Weather & Spatial streams query Outage stream) | Softmax modality gating + Completeness-Weighted Hurdle Multi-Task Loss | **78.79%** | **0.8658** | **0.6962** |

---

## 4. Quick-Start & Installation

Pre-computed 3,010-county forecasts (`data/processed/`), evaluation metrics (`artifacts/metrics/`), diagnostic plots (`artifacts/plots/`), and trained model checkpoints (`artifacts/checkpoints/`) are included in the repository so you can run the dashboard, API, and tests immediately after cloning.

### Prerequisites
- **Python 3.10+** (tested on Python 3.12)
- **Node.js 18+** & **npm** (for building the React + TypeScript frontend)
- *(Optional)* **Java 17 + sbt** for compiling the Scala Spark pipeline (`spark-scala/`)

### 4.1 Clone & Install Dependencies

```bash
git clone https://github.com/jahnavi-1019/gridpulse.git
cd gridpulse

# 1. Create and activate a Python virtual environment (recommended)
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Install and build the React + TypeScript frontend
cd frontend
npm install
npm run build
cd ..
```

### 4.2 Run the Dashboard & REST API

**Cross-platform (Linux / macOS / Windows):**
```bash
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

**Windows One-Click Launcher:**
Double-click `run_gridpulse.bat` (auto-builds `frontend/dist` if missing, binds to `0.0.0.0:8000`, prints your LAN URL, and opens `http://localhost:8000`).

- **Interactive Dashboard**: `http://localhost:8000`
- **Swagger / OpenAPI Docs**: `http://localhost:8000/docs`
- **Local Network (LAN) Access**: `http://<your-local-ip>:8000`

**Frontend Dev Mode (Hot Reload):**
```bash
# Terminal 1 — FastAPI backend
uvicorn backend.app.main:app --reload --port 8000

# Terminal 2 — Vite dev server (proxies /api and /plots to :8000)
cd frontend && npm run dev
```

### 4.3 Run the Test Suite

```bash
pytest -q
```

### 4.4 Launch the Live Apache Spark Web UI (Optional)

```bash
python launch_spark_ui.py
# Or on Windows: open_spark_ui.bat
```

---

## 5. REST API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health check, county count, and active winning model |
| `GET` | `/api/counties` | All 3,010 US counties with 24h/48h forecasts, risk tiers, and VTEC weather metadata (supports `?state=` and `?risk_tier=`) |
| `GET` | `/api/models` | Ranked leaderboard of all 6 trained hybrid architectures |
| `GET` | `/api/predictions/{county_fips}` | Full county deep-dive, conformal intervals, spatial neighbors, historical trend, and 6-model consensus |
| `POST` | `/api/predict` | Live what-if VTEC weather scenario simulation for a county FIPS |
| `GET` | `/api/model-metrics` | Complete 16-metric evaluation report across 2021 Val, 2022 Test, and 15% Geo Holdout splits |
| `GET` | `/api/regional-risk` | National risk distribution, state reliability rankings, and top-25 WFO clusters |
| `GET` | `/api/data-quality` | Phase 1 telemetry completeness and dataset profiling audit |

---

## 6. Repository Structure

```text
gridpulse/
├── .github/workflows/ci.yml                   # GitHub Actions CI (pytest + TypeScript/Vite build)
├── configs/
│   └── gridpulse_config.yaml                  # Central configuration (splits, tiers, VTEC taxonomy, paths)
├── dataset/
│   ├── README.md                              # Raw dataset acquisition guide (excluded >1 GB CSVs)
│   └── Missing_Data_Sensitivity_Summary.csv   # 4 empirical completeness loss-weighting sensitivity tiers
├── data/
│   └── processed/                             # County spatial graph, modeling panel & 3,010-county forecasts Parquet
├── docs/
│   ├── PHASE1_DATASET_PROFILING_REPORT.md     # Full schema, coverage & completeness audit
│   └── PHASE1_IMPLEMENTATION_PLAN.md          # End-to-end 9-phase architecture & modeling specification
├── spark-scala/
│   ├── build.sbt                              # Scala 2.12 + Apache Spark 3.5 build definition
│   └── src/
│       ├── main/scala/com/gridpulse/pipeline/GridPulseSparkPipeline.scala
│       └── test/scala/com/gridpulse/pipeline/GridPulseSparkPipelineSpec.scala
├── ml/
│   ├── data/profile_datasets.py               # Phase 1 dataset profiling engine
│   ├── graph/build_county_graph.py            # Phase 3 Queen-contiguity + WFO spatial graph builder (26,185 edges)
│   ├── preprocessing/build_dataset_pipeline.py# Phase 2 & 3 distributed Parquet preprocessing & feature pipeline
│   ├── features/sequence_builder.py           # Leak-free train-only scaler, 24h sequence & graph tensor loader
│   ├── models/                                # PyTorch / PyG / GBDT implementations for all 6 hybrid models
│   ├── training/train_and_evaluate_all.py     # Unified training, MLflow logging, checkpointing & inference
│   └── evaluation/                            # 16 statistical metrics + publication-quality diagnostic plots
├── notebooks/                                 # 3 modular, pre-executed research notebooks (2+2+2 models)
│   ├── GridPulse_Notebook_1_Models_1_and_2_XGBoost_LSTM_and_LightGBM_TCN.ipynb
│   ├── GridPulse_Notebook_2_Models_3_and_4_CNN_BiLSTM_Attention_and_GNN_GRU.ipynb
│   └── GridPulse_Notebook_3_Models_5_and_6_STGNN_TFT_and_Weather_Aware_Hybrid.ipynb
├── backend/
│   ├── app/main.py                            # FastAPI entry point & static React build mounting
│   ├── routes/api_routes.py                   # REST API endpoints
│   ├── services/forecast_service.py           # Parquet & checkpoint inference service
│   └── schemas/api_schemas.py                 # Pydantic v2 validation schemas
├── frontend/                                  # React 18 + TypeScript + Vite + Tailwind CSS dashboard
│   └── src/
│       ├── App.tsx                            # Multi-view command center dashboard
│       ├── maps/InteractiveUSCountyMap.tsx    # Interactive US SVG map (wheel zoom, state borders, VTEC filter)
│       ├── components/CountyInspectorPanel.tsx# County deep-dive & live VTEC scenario simulator
│       └── pages/                             # Regional Reliability, Model Evaluation & Data Quality pages
├── artifacts/
│   ├── checkpoints/                           # Trained .pt and .joblib checkpoints for all 6 models
│   ├── metrics/                               # JSON evaluation reports & NPZ test predictions
│   └── plots/                                 # Diagnostic PNG plots & architecture diagrams
├── tests/
│   └── test_gridpulse_suite.py                # Anti-leakage, metric, neural forward-pass & FastAPI tests
├── launch_spark_ui.py                         # Live Apache Spark Web UI launcher (port 4040)
├── run_gridpulse.bat                          # Windows one-click server launcher
├── open_spark_ui.bat                          # Windows Spark UI launcher
├── pyproject.toml                             # Project metadata & pytest configuration
├── requirements.txt                           # Python dependencies
└── LICENSE                                    # MIT License
```

> **Raw Datasets (`>1.1 GB`)**: The raw EAGLE-I CSVs, NWS VTEC warnings CSV, and US Census county shapefile are intentionally excluded from Git via `.gitignore`. See [`dataset/README.md`](dataset/README.md) for download sources and full ETL reproduction commands.

---

## 7. Dashboard Capabilities & Interactive Map Features

1. **Cursor-Centered Mouse Wheel Zoom In / Zoom Out**:
   - Rolling the mouse wheel over the US map zooms in and out centered on where your cursor points.
   - Page scroll is isolated so the browser does not scroll away during map interaction; double-click to zoom in.
2. **Zoom-Scale Retention Across County Selection**:
   - Selecting a county (from the table, search, or map) preserves the active zoom scale and pans smoothly when needed.
3. **Severe Weather Condition Filter Ribbon**:
   - Classifies active NWS VTEC warnings into 6 impact categories:
     - **Severe Convective / Thunderstorm** (`SV`, `TOR`, `SVS`)
     - **Tornado Hazard** (`TO`, `TOR`)
     - **Winter Storm / Blizzard** (`WS`, `BZ`, `IS`, `WW`)
     - **High Wind / Gale** (`HW`, `WI`, `GL`)
     - **Hurricane / Tropical Storm** (`HU`, `TR`, `TY`)
     - **Flood / Excessive Rain** (`FL`, `FF`, `FA`)
   - Live counter cards filter the map and county directory on click.
4. **Risk Areas Counter Ribbon & Affected Meters**:
   - Real-time counts for **Total High-Risk** ($\ge 52\%$), **Critical** ($\ge 72\%$), **High** (52–71%), **Moderate** (32–51%), and **Low** ($< 32\%$) counties, alongside standardized **Affected Meters** with 90% split-conformal confidence bounds.

---

## 8. Contributors & Research Pillars

| Member | Research Pillar | Models & Primary Code Ownership |
| :--- | :--- | :--- |
| **Jahnavi** | Big Data Engineering, Lakehouse Pipelines & Tree-Recurrence Hybrids | **Model 1** (XGBoost + LSTM), **Model 2** (LightGBM + Dilated TCN), `spark-scala/`, `ml/data/`, `ml/preprocessing/`, `notebooks/GridPulse_Notebook_1_...ipynb` |
| **Divyesh** | Spatial Graph Engineering, Deep Convolutions & Recurrent Networks | **Model 3** (CNN + BiLSTM + Attention), **Model 4** (GNN + GRU), `ml/graph/`, `ml/features/`, `artifacts/plots/`, `notebooks/GridPulse_Notebook_2_...ipynb` |
| **Aejaz** | Spatiotemporal Transformers, Conformal Prediction & Full-Stack GIS | **Model 5** (ST-GNN + TFT), **Model 6** (Weather-Aware Multimodal Hybrid), `ml/models/base_hurdle.py`, `backend/`, `frontend/`, `notebooks/GridPulse_Notebook_3_...ipynb` |

---

## 9. License

This project is licensed under the [MIT License](LICENSE).
