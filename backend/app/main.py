"""
Phase 7: GridPulse FastAPI Application Entry Point.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.routes.api_routes import router as api_router

app = FastAPI(
    title="GridPulse — Spatiotemporal Weather-Aware Power Outage Forecasting API",
    description=(
        "Production REST API serving 24-hour and 48-hour county-level power outage occurrence, "
        "magnitude, duration, and regional reliability forecasts across 3,010 US counties "
        "from 6 trained hybrid deep & graph learning architectures."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def disable_browser_cache(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


app.include_router(api_router)

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]

PLOTS_DIR = WORKSPACE_ROOT / "artifacts" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/plots", StaticFiles(directory=str(PLOTS_DIR)), name="plots")

FRONTEND_DIST = WORKSPACE_ROOT / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
