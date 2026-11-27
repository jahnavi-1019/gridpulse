"""
Phase 7: Pydantic v2 Schemas for the GridPulse FastAPI Backend.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    models_ready: bool
    num_counties_loaded: int
    best_model_id: Optional[str] = None
    best_model_name: Optional[str] = None
    timestamp_utc: str


class PredictRequest(BaseModel):
    county_fips: str = Field(..., description="5-digit US County FIPS code, e.g. '01001' or '06037'")
    timestamp_utc: Optional[str] = Field(
        default="2022-12-23T18:00:00Z",
        description="Prediction origin timestamp in ISO-8601 UTC format",
    )
    model_id: Optional[str] = Field(
        default=None,
        description="Optional model identifier (defaults to empirically selected winning model)",
    )
    active_vtec_override: Optional[List[str]] = Field(
        default=None,
        description="Optional list of active VTEC warning codes (e.g. ['SV', 'TO']) for scenario simulation",
    )


class HorizonPrediction(BaseModel):
    horizon_hours: int
    outage_probability: float
    outage_predicted: int
    severe_outage_probability: float
    expected_magnitude_customers: float
    magnitude_ci_90_low: float
    magnitude_ci_90_high: float
    expected_duration_hours: float
    duration_ci_90_low: float
    duration_ci_90_high: float
    risk_tier: str


class PredictResponse(BaseModel):
    county_fips: str
    county_name: str
    state: str
    wfo: str
    lat: float
    lon: float
    prediction_timestamp_utc: str
    model_id: str
    model_display_name: str
    source_completeness_pct: float
    completeness_tier: str
    has_daily_availability_record: bool
    forecast_24h: HorizonPrediction
    forecast_48h: HorizonPrediction
    active_weather_hazards: List[str]
    weather_severity_index: float
    all_models_comparison: List[Dict[str, Any]]


class CountyMapPoint(BaseModel):
    fips_code: str
    county_name: str
    state: str
    wfo: str
    lat: float
    lon: float
    area_km2: float
    prob_24h: float
    prob_48h: float
    pred_mag_24h: float
    pred_mag_48h: float
    pred_dur_24h: float
    pred_dur_48h: float
    severe_outage_prob_24h: float
    severe_outage_prob_48h: float
    risk_tier_24h: str
    risk_tier_48h: str
    weather_severity_index: float
    matched_vtec: str
    effective_completeness_pct: float
    num_physical_neighbors: int
