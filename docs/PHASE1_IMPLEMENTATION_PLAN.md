# GridPulse — Complete Master Implementation Plan (6 Upgraded Hybrid Models)

## 1. Core Forecasting Capabilities (24-Hour & 48-Hour Horizons)

For any US county (`fips_code`) and prediction origin timestamp $t$ (in UTC), GridPulse produces a complete **Multi-Horizon, Multi-Task Forecast Package**:

| Target / Output | 24-Hour Horizon $(t, t+24\text{h}]$ | 48-Hour Horizon $(t, t+48\text{h}]$ | Mathematical Formulation & Output Type |
| :--- | :--- | :--- | :--- |
| **1. New Outage Occurrence** | `outage_next_24h` | `outage_next_48h` | Binary classification ($\{0, 1\}$) + Isotonic/Platt-calibrated probability $\hat{p}_{24}, \hat{p}_{48} \in [0, 1]$ enforcing monotonicity $\hat{p}_{48} \ge \hat{p}_{24}$. |
| **2. Severe Outage Risk** | `severe_risk_24h` | `severe_risk_48h` | Probability that a new outage exceeds the severe threshold ($\ge 1,000$ customers or $\ge 90\text{th}$ percentile of county baseline `median_sum`). |
| **3. Expected Outage Magnitude** | `future_max_outage_24h` | `future_max_outage_48h` | Continuous customer peak prediction via Two-Stage Hurdle coupling $\hat{y} = \hat{p} \cdot (\exp(\hat{\mu}_{\log}) - 1)$ + Conformal 90% prediction interval $[P_{10}, P_{90}]$. |
| **4. Expected Outage Duration** | `future_duration_24h` | `future_duration_48h` | Continuous duration (hours) prediction via Two-Stage Hurdle coupling + Conformal 90% prediction interval $[P_{10}, P_{90}]$. |
| **5. Spatiotemporal Regional Risk** | `regional_risk_24h` | `regional_risk_48h` | Composite index combining county forecast probability, active NWS VTEC weather hazard severity, and neighboring county spatial spillover risk. |

---

## 2. The Final Selection of 6 Upgraded Hybrid Models

We retain the **exact 6 required hybrid architectures**, upgrading their internal spatial, temporal, and loss mechanisms so each model is genuinely distinct and research-grade:

### Model 1: **XGBoost + LSTM (`model_1_xgboost_lstm`)**
- **Temporal Branch**: 2-layer PyTorch LSTM (`lookback = 24h`) encoding sequential hourly outage magnitudes (`max_rolling_avg`), completeness weights, and active VTEC warning counts into a 64-D temporal embedding.
- **Structured Branch**: Multi-output GPU-accelerated `XGBoost` trees trained on 45+ engineered lag, rolling frequency, VTEC phenomenon, calendar, and 1-hop spatial neighbor features.
- **Trainable Fusion Layer**: Out-of-fold Ridge/MLP stacking meta-learner with Hurdle probability-severity coupling and isotonic probability calibration.

### Model 2: **LightGBM + Dilated Causal TCN (`model_2_lightgbm_tcn`)**
- **Temporal Branch**: Multi-layer Causal Dilated Temporal Convolutional Network (`dilation = [1, 2, 4, 8]`, kernel size `3`, weight normalization, residual skip connections) capturing multi-scale temporal escalation patterns without recurrent bottlenecks.
- **Structured Branch**: Leaf-wise histogram `LightGBM` ensembles with completeness-tier sample weights.
- **Trainable Fusion Layer**: Gated Residual Fusion Network that dynamically weights LightGBM structured logits and TCN causal temporal features.

### Model 3: **Multi-Scale 1D-CNN + BiLSTM + Multi-Head Attention (`model_3_cnn_bilstm_attention`)**
- **Local Temporal Extraction**: Parallel 1D Convolutional filters (`kernels = [3, 5, 7]`) capturing sudden hourly outage spikes and rapid weather onset.
- **Sequence & Context Encoding**: 2-layer Bidirectional LSTM over the historical sequence followed by **Multi-Head Additive Temporal Attention** that learns interpretable attention weights over the past 24 hours.
- **Multi-Task Head**: Joint 24h and 48h classification, log-magnitude, and log-duration heads with monotonic horizon constraints.

### Model 4: **Multi-Graph GNN (GraphSAGE/GAT) + GRU (`model_4_gnn_gru`)**
- **Spatial Graph Branch**: PyTorch Geometric GNN operating over a **Dual Spatial Graph**:
  1. **Physical County Boundary Graph ($A_{\text{geo}}$)**: Queen-contiguity county adjacency constructed from the US Census county boundary shapefile (`cb_2022_us_county_500k.shp`).
  2. **WFO Weather-Corridor Graph ($A_{\text{WFO}}$)**: Edges connecting counties served by the same NWS Weather Forecast Office (`WFO`).
- **Temporal Branch**: Gated Recurrent Unit (`GRU`) updating node-level hidden states across time to model cross-county cascade propagation.

### Model 5: **Spatiotemporal GNN + Temporal Fusion Transformer (`model_5_stgnn_tft`)** *(Primary Research Candidate)*
- **Spatial Branch**: 2-layer Graph Attention Network (`GATv2Conv`) with edge-distance and shared-WFO attributes plus a learned **Self-Adaptive Adjacency Matrix** $A_{\text{adap}} = \text{SoftMax}(\text{ReLU}(E_1 E_2^\top))$.
- **Temporal Fusion Transformer (TFT)**:
  - **Static Covariate Encoders**: County FIPS embedding, state/WFO embedding, baseline `median_sum`, historical telemetry completeness tier.
  - **Historical Variable Selection Network (VSN)**: Selects salient past outage lags (`1h..24h`, `7d/30d` frequency) and historical VTEC warning streams.
  - **Known-Future Variable Selection Network**: Deterministic future calendar encodings (`hour`, `day_of_week`, `month`, `weekend`, `holiday`) for $(t, t+48\text{h}]$ plus **active warning persistence** (scheduled `EXPIRED` horizon of warnings already issued at $\tau \le t$).
  - **Gated Residual Networks (GRN) + Interpretable Multi-Head Attention**: Produces multi-horizon point and quantile ($P_{10}, P_{50}, P_{90}$) forecasts plus interpretable variable and temporal importance scores.

### Model 6: **Weather-Aware Multimodal CNN + BiLSTM + GNN + Cross-Modal Attention (`model_6_weather_aware_hybrid`)**
- **Branch 1 (Outage Dynamics Stream)**: 1D-CNN + BiLSTM dedicated exclusively to historical outage magnitude, duration, and recovery trajectories.
- **Branch 2 (NWS VTEC Weather Stream)**: 1D-CNN + BiLSTM dedicated exclusively to multi-channel VTEC weather warning time series (`SV`, `TO`, `FF/FL`, `WS/WW`, `WI/HW`, `TR/HU`, `HT/EH`, `FW`, `SIG` level, and warning duration).
- **Branch 3 (Spatial Neighborhood Stream)**: 2-layer GNN aggregating concurrent outage and weather exposure from neighboring counties.
- **Cross-Modal Attention Fusion**: Multi-Head Cross-Attention where the Weather and Spatial streams query the Outage stream, feeding 6 task-specific prediction heads trained with our **Completeness-Weighted Hurdle Multi-Task Loss**.

---

## 3. Shared Research Upgrades Built Into All 6 Models

1. **Completeness-Weighted Loss Function (From `Missing_Data_Sensitivity_Summary.csv`)**:
   - Every training observation $(c, t)$ is weighted by its empirical telemetry reliability:
     $$w(c, t) = 1 - \frac{\text{Median\_Relative\_Difference}(\text{tier}_{c,t})}{100} \in \{1.00,\ 0.8125,\ 0.5625,\ 0.25\}$$
2. **Hurdle Log-Scale Regression + Conformal Prediction Intervals**:
   - Regression targets (`future_max_outage_24h/48h`, `future_duration_24h/48h`) are modeled in $\log(1 + y)$ space, coupled with calibrated occurrence probabilities, and wrapped with split-conformal calibration on the 2021 validation set to output guaranteed 90% prediction intervals.
3. **Comprehensive 16-Metric Evaluation Suite**:
   - **9 Regression Metrics**: `MAE`, `MSE`, `RMSE`, `MAPE` (safe zero-masked / symmetric), `R²`, `Adjusted R²`, `Pearson Corr`, `Theil's U` (both $U_1$ and $U_2$ documented), and `NSE` (Nash-Sutcliffe Efficiency).
   - **7 Classification Metrics**: `Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`, `PR-AUC`, and `Brier Score`.

---

## 4. Phase-by-Phase Execution Roadmap

- **PHASE 1 (Completed)**: Environment audit, dataset profiling of all 4 CSVs (`3.57M` outage rows, `1.05M` availability rows, `4.15M` NWS warning rows), schema & timestamp verification, folder scaffolding, and architecture plan.
- **PHASE 2 (Next — Apache Spark + Scala Preprocessing Pipeline)**:
  - Close background Excel file locks on `NWS_WARNINGS_COMBINED_data_Updated.csv`.
  - Build and execute the Scala Spark pipeline (`spark-scala/src/main/scala/com/gridpulse/pipeline/GridPulsePreprocessor.scala`) to clean, deduplicate, normalize 5-digit FIPS, parse UTC timestamps across formats, join daily source availability and NWS VTEC warnings causally (`ISSUED <= t < EXPIRED`), construct the county-hour observation panel, compute all 6 targets (`outage_next_24h/48h`, `future_max_outage_24h/48h`, `future_duration_24h/48h`) without future leakage, and write partitioned Parquet files to `data/processed/`.
- **PHASE 3 (Feature Engineering & County Graph Construction)**:
  - Download the official US Census County Shapefile (`cb_2022_us_county_500k.shp`).
  - Build the Queen-contiguity county graph + WFO graph (`edge_index`, `edge_attr`, GeoJSON map polygons).
  - Compute all lagged outage features (`1h, 3h, 6h, 12h, 24h`, `7d/30d` frequency, completed-event historical max/duration, time-since-last-outage), VTEC weather features, temporal/holiday features, and neighboring-county spatial features.
- **PHASE 4 (Implement & Train Models 1, 2, and 3)**:
  - Implement, train, validate, and checkpoint `Model 1 (XGBoost + LSTM)`, `Model 2 (LightGBM + TCN)`, and `Model 3 (CNN + BiLSTM + Attention)` with MLflow tracking.
- **PHASE 5 (Implement & Train Models 4, 5, and 6)**:
  - Implement, train, validate, and checkpoint `Model 4 (GNN + GRU)`, `Model 5 (ST-GNN + TFT)`, and `Model 6 (Weather-Aware Multimodal CNN + BiLSTM + GNN + Attention)`.
- **PHASE 6 (Comprehensive Evaluation & Model Selection)**:
  - Compute all 9 regression metrics and 7 classification metrics across 24h, 48h, magnitude, duration, and the held-out geographical generalization test set.
  - Generate all diagnostic plots (ROC, PR, calibration, confusion matrices, actual vs. predicted, residuals, horizon comparison, feature/attention importance) and select the winning model based strictly on empirical metrics.
- **PHASE 7 (FastAPI Backend)**:
  - Implement all 7 REST endpoints (`/api/health`, `/api/counties`, `/api/models`, `/api/predict`, `/api/predictions/{county_fips}`, `/api/model-metrics`, `/api/regional-risk`) serving real trained checkpoints and Parquet data.
- **PHASE 8 (React + TypeScript + Tailwind + Interactive US County Map Dashboard)**:
  - Build the 6-page GridPulse research dashboard (Overview, Interactive US County Map with 24h/48h & VTEC overlays, County Forecast Detail, Regional Reliability, 6-Model Evaluation Suite, and Data Quality Audit).
- **PHASE 9 (Testing & Documentation)**:
  - Run unit, integration, temporal anti-leakage, and API inference tests (`pytest`), and finalize `README.md` and user documentation.
