"""
Phase 7: FastAPI REST Endpoints for GridPulse.

Implements all required endpoints:
- GET  /api/health
- GET  /api/counties
- GET  /api/models
- POST /api/predict
- GET  /api/predictions/{county_fips}
- GET  /api/model-metrics
- GET  /api/regional-risk
- GET  /api/data-quality
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Query

from backend.schemas.api_schemas import (
    HealthResponse,
    PredictRequest,
    PredictResponse,
)
from backend.services.forecast_service import GridPulseService

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
service = GridPulseService(WORKSPACE_ROOT)

router = APIRouter(prefix="/api", tags=["GridPulse Forecasting API"])


@router.get("/health", response_model=HealthResponse)
def get_health() -> Dict[str, Any]:
    return service.get_health()


@router.get("/counties")
def get_counties(
    state: Optional[str] = Query(default=None, description="Filter by US state name"),
    risk_tier: Optional[str] = Query(default=None, description="Filter by 24h risk tier"),
) -> List[Dict[str, Any]]:
    return service.get_map_counties(state=state, risk_tier=risk_tier)


@router.get("/models")
def get_models() -> Dict[str, Any]:
    service.reload_artifacts()
    service.ensure_ready()
    return {
        "best_model_id": service.comparison_report["best_model_id"],
        "best_model_name": service.comparison_report["best_model_name"],
        "ranking": service.comparison_report["ranking"],
    }


@router.post("/predict", response_model=PredictResponse)
def post_predict(req: PredictRequest) -> PredictResponse:
    return service.run_custom_prediction(req)


@router.get("/predictions/{county_fips}")
def get_county_prediction(
    county_fips: str,
    model_id: Optional[str] = Query(default=None, description="Optional specific model_id"),
) -> Dict[str, Any]:
    return service.get_county_full_detail(county_fips, model_id=model_id)


@router.get("/model-metrics")
def get_model_metrics() -> Dict[str, Any]:
    service.reload_artifacts()
    service.ensure_ready()
    return service.comparison_report


@router.get("/regional-risk")
def get_regional_risk() -> Dict[str, Any]:
    return service.get_regional_risk_summary()


@router.get("/data-quality")
def get_data_quality() -> Dict[str, Any]:
    return service.phase1_profile
