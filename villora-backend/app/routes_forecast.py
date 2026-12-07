"""API routes for cold-start ML demand forecasts and logistics-cliff dynamic price tiers."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query
from pymongo.database import Database

from . import db
from .services import ml_forecast

router = APIRouter(prefix="/api", tags=["ml-forecast"])


@router.get("/forecast/tiers")
def list_dynamic_tiers():
    """Return all pre-computed logistics-cliff dynamic price tiers."""
    return ml_forecast.get_dynamic_tiers()


@router.get("/forecast/tiers/{product_group}")
def dynamic_tiers_for_product(product_group: str):
    """Return logistics-cliff dynamic price tiers for a given product_group."""
    return ml_forecast.get_dynamic_tiers(product_group)


@router.get("/forecast/{village_id}")
def village_demand_forecast(
    village_id: str,
    year_month: Optional[str] = Query(default=None, description="Target YYYY-MM (defaults to latest available)"),
    d: Database = Depends(db.get_db),
):
    """Return cold-start demand, flex share, brand split, and tier-cliff nudge targets for a village."""
    return ml_forecast.forecast_village(d, village_id=village_id, year_month=year_month)
