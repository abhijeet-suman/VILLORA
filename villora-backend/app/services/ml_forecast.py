"""Cold-start demand forecasting and logistics-cliff dynamic tier service.

Loads pre-trained LightGBM models and dynamic_price_tiers.json from
villora-backend/ml/ lazily so core backend startup never fails if optional
ML dependencies (lightgbm, pandas, numpy) are not installed.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from fastapi import HTTPException
from pymongo.database import Database

from ..auction import next_tier, unit_price

ML_DIR = Path(__file__).resolve().parents[2] / "ml"
LGBM_DIR = ML_DIR / "models" / "villora_lightgbm"
DYNAMIC_TIERS_PATH = ML_DIR / "dynamic_price_tiers.json"
FORECAST_CSV_PATH = ML_DIR / "village_monthly_forecast_dataset.csv"
BRAND_CSV_PATH = ML_DIR / "village_month_brand_dataset.csv"

# Maps backend product_group keys -> keys in dynamic_price_tiers.json
PRODUCT_GROUP_TO_TIER_KEY: dict[str, str] = {
    "cooking-oil": "sunflower_oil",
    "sunflower-oil": "sunflower_oil",
    "sunflower_oil": "sunflower_oil",
    "sona-masoori-rice": "sona_masoori_rice",
    "sona_masoori_rice": "sona_masoori_rice",
    "ragi": "ragi",
}


@lru_cache(maxsize=1)
def _load_dynamic_tiers_raw() -> dict[str, Any]:
    if not DYNAMIC_TIERS_PATH.exists():
        return {}
    return json.loads(DYNAMIC_TIERS_PATH.read_text(encoding="utf-8"))


def get_dynamic_tiers(product_group: Optional[str] = None) -> dict[str, Any]:
    """Return logistics-cliff dynamic price tiers from ml/dynamic_price_tiers.json."""
    raw = _load_dynamic_tiers_raw()
    if product_group is None:
        return raw
    key = PRODUCT_GROUP_TO_TIER_KEY.get(product_group.strip().lower(), product_group.strip().lower())
    entry = raw.get(key)
    if not entry:
        raise HTTPException(404, f"No dynamic price tiers found for '{product_group}'")
    return entry


def get_dynamic_tiers_for_pool(product_group: str) -> Optional[list[dict[str, Any]]]:
    """Return pool-compatible tier dicts [{'from_qty', 'to_qty', 'price'}] or None."""
    raw = _load_dynamic_tiers_raw()
    key = PRODUCT_GROUP_TO_TIER_KEY.get((product_group or "").strip().lower())
    if not key or key not in raw:
        return None
    return [
        {
            "from_qty": t["from_qty"],
            "to_qty": t.get("to_qty"),
            "price": t["unit_price"],
        }
        for t in raw[key].get("price_tiers", [])
    ]


def _infer_tier_key(name: str = "", category: str = "", product_group: str = "") -> Optional[str]:
    pg = (product_group or "").strip().lower()
    if pg in PRODUCT_GROUP_TO_TIER_KEY:
        return PRODUCT_GROUP_TO_TIER_KEY[pg]
    text = f"{name} {category}".lower()
    if "sunflower" in text or "cooking oil" in text:
        return "sunflower_oil"
    if "sona masoori" in text or ("rice" in text and "grain" in text or "sona" in text or "rice" in name.lower()):
        return "sona_masoori_rice"
    if "ragi" in text or "finger millet" in text:
        return "ragi"
    return None


def resolve_dynamic_tiers_for_product(
    *,
    name: str = "",
    category: str = "",
    product_group: str = "",
    base_price: Optional[float] = None,
) -> Optional[list[dict[str, Any]]]:
    """Build ML logistics-cliff pool tiers, anchored to supplier base_price if provided."""
    raw = _load_dynamic_tiers_raw()
    key = _infer_tier_key(name=name, category=category, product_group=product_group)
    if not key or key not in raw:
        return None
    raw_tiers = raw[key].get("price_tiers", [])
    if not raw_tiers:
        return None

    ml_t0 = float(raw_tiers[0]["unit_price"])
    anchor = float(base_price) if (base_price is not None and base_price > 0) else ml_t0
    out: list[dict[str, Any]] = []
    for idx, t in enumerate(raw_tiers):
        if idx == 0:
            price = round(anchor, 2)
        else:
            ratio = float(t["unit_price"]) / max(ml_t0, 1e-6)
            price = round(min(anchor - 0.5 * idx, anchor * ratio), 2)
            price = max(1.0, price)
        out.append({
            "from_qty": t["from_qty"],
            "to_qty": t.get("to_qty"),
            "price": price,
        })
    return out


def build_supplier_tiers_from_ml(
    *,
    name: str = "",
    category: str = "",
    product_group: str = "",
    base_price: Optional[float] = None,
) -> Optional[list[dict[str, Any]]]:
    """Return SupplierPriceTier-compatible dicts [{'min_qty', 'max_qty', 'price_per_unit'}]."""
    pool_tiers = resolve_dynamic_tiers_for_product(
        name=name, category=category, product_group=product_group, base_price=base_price
    )
    if not pool_tiers:
        return None
    return [
        {
            "min_qty": 1 if float(t["from_qty"]) <= 0 else float(t["from_qty"]),
            "max_qty": float(t["to_qty"]) if t.get("to_qty") is not None else None,
            "price_per_unit": float(t["price"]),
        }
        for t in pool_tiers
    ]


@lru_cache(maxsize=1)
def _load_ml_bundle() -> dict[str, Any]:
    """Lazily load LightGBM boosters, feature schema, and reference datasets."""
    try:
        import lightgbm as lgb
        import numpy as np
        import pandas as pd
    except ImportError as exc:
        raise HTTPException(
            503,
            f"ML forecasting dependencies are not installed ({exc}). "
            "Install villora-backend/ml/requirements-ml.txt to enable /api/forecast.",
        ) from exc

    schema_path = LGBM_DIR / "feature_schema.json"
    if not schema_path.exists():
        raise HTTPException(503, "ML feature_schema.json not found in villora-backend/ml/models/villora_lightgbm/")

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    active_clf = lgb.Booster(model_file=str(LGBM_DIR / "active_hurdle_clf.txt"))
    demand_model = lgb.Booster(model_file=str(LGBM_DIR / "demand_model.txt"))
    flex_model = lgb.Booster(model_file=str(LGBM_DIR / "flex_model.txt"))
    brand_model = lgb.Booster(model_file=str(LGBM_DIR / "brand_model.txt"))

    fc_df = pd.read_csv(FORECAST_CSV_PATH)
    bl_df = pd.read_csv(BRAND_CSV_PATH)

    return {
        "np": np,
        "pd": pd,
        "schema": schema,
        "active_clf": active_clf,
        "demand_model": demand_model,
        "flex_model": flex_model,
        "brand_model": brand_model,
        "fc_df": fc_df,
        "bl_df": bl_df,
    }


def _resolve_village_rows(
    bundle: dict[str, Any],
    d: Optional[Database],
    village_id: str,
    year_month: Optional[str],
):
    """Resolve village_id (DB id, v_XX code, or village name) to forecast & brand rows."""
    fc_df = bundle["fc_df"]
    bl_df = bundle["bl_df"]

    target_ym = year_month or str(fc_df["year_month"].max())
    if target_ym not in set(fc_df["year_month"].astype(str)):
        raise HTTPException(404, f"No calendar/weather features available for year_month '{target_ym}'")

    raw_key = str(village_id).strip()
    village_name: Optional[str] = None
    db_households: Optional[int] = None

    # 1. Try matching directly in dataset by village_id (e.g. 'v_09') or village_name
    sub = fc_df[(fc_df["village_id"].astype(str).str.lower() == raw_key.lower()) & (fc_df["year_month"] == target_ym)]
    if sub.empty:
        sub = fc_df[(fc_df["village_name"].astype(str).str.lower() == raw_key.lower()) & (fc_df["year_month"] == target_ym)]

    # 2. Try resolving from MongoDB d.villages if available
    if sub.empty and d is not None:
        vdoc = None
        if raw_key.isdigit():
            vdoc = d.villages.find_one({"_id": int(raw_key)})
        if vdoc is None:
            vdoc = d.villages.find_one({"village_code": {"$regex": f"^{re.escape(raw_key)}$", "$options": "i"}})
        if vdoc is None:
            vdoc = d.villages.find_one({"name": {"$regex": f"^{re.escape(raw_key)}$", "$options": "i"}})

        if vdoc is not None:
            village_name = vdoc.get("name")
            sub = fc_df[
                (fc_df["village_name"].astype(str).str.lower() == str(village_name).lower())
                & (fc_df["year_month"] == target_ym)
            ]
            if sub.empty:
                # Cold-start synthesis for a newly onboarded Kolar village not in training CSV
                db_households = d.households.count_documents({"village": village_name}) or 50
                template = fc_df[(fc_df["village_id"] == "v_01") & (fc_df["year_month"] == target_ym)].copy()
                if not template.empty:
                    scale = db_households / max(float(template["verified_households"].iloc[0]), 1.0)
                    template["village_id"] = str(vdoc["_id"])
                    template["village_name"] = village_name
                    template["verified_households"] = db_households
                    template["total_family_members"] = (template["total_family_members"] * scale).round().astype(int)
                    template["total_cattle"] = (template["total_cattle"] * scale).round().astype(int)
                    template["effective_grain_consumers"] = (template["effective_grain_consumers"] * scale).round(1)
                    sub = template

    if sub.empty:
        raise HTTPException(404, f"Village '{village_id}' not found in forecast dataset or database")

    resolved_vid = str(sub["village_id"].iloc[0])
    resolved_vname = village_name or str(sub["village_name"].iloc[0])

    # Match brand rows for this village (or fallback to v_01 brand template for cold-start DB villages)
    b_sub = bl_df[(bl_df["village_id"].astype(str) == resolved_vid) & (bl_df["year_month"] == target_ym)].copy()
    if b_sub.empty:
        b_sub = bl_df[(bl_df["village_id"] == "v_01") & (bl_df["year_month"] == target_ym)].copy()
        b_sub["village_id"] = resolved_vid
        b_sub["village_name"] = resolved_vname
        b_sub["village_type"] = str(sub["village_type"].iloc[0])

    return sub.copy(), b_sub, target_ym, resolved_vid, resolved_vname


def _prepare_frame(df, feature_cols: list[str], cat_cols: list[str]):
    X = df[feature_cols].copy()
    for c in cat_cols:
        if c in X.columns:
            X[c] = X[c].astype("category")
    for c in X.select_dtypes(include="bool").columns:
        X[c] = X[c].astype(int)
    return X


def forecast_village(
    d: Optional[Database],
    village_id: str,
    year_month: Optional[str] = None,
) -> dict[str, Any]:
    """Run cold-start 2-stage hurdle demand, flex-share, brand-split, and tier-cliff forecast."""
    bundle = _load_ml_bundle()
    np = bundle["np"]
    schema = bundle["schema"]

    sub, b_sub, target_ym, resolved_vid, resolved_vname = _resolve_village_rows(bundle, d, village_id, year_month)

    X_dem = _prepare_frame(sub, schema["demand_feature_cols"], schema["demand_cat_cols"])
    p_active = bundle["active_clf"].predict(X_dem)
    raw_qty = np.clip(np.expm1(bundle["demand_model"].predict(X_dem)), 0.0, None)
    pred_qty = np.where(p_active >= 0.5, raw_qty, 0.0)
    pred_flex_share = np.clip(bundle["flex_model"].predict(X_dem), 0.0, 1.0)
    pred_flex_qty = pred_qty * pred_flex_share

    sub["pred_active_prob"] = np.round(p_active, 4)
    sub["pred_qty"] = np.round(pred_qty, 1)
    sub["pred_flex_share"] = np.round(pred_flex_share, 4)
    sub["pred_flex_qty"] = np.round(pred_flex_qty, 1)

    # Brand allocator predictions merged with village-level demand covariates
    v_cov_cols = [
        "village_id", "year_month", "product_group",
        "budget_tier_share", "premium_tier_share", "flex_buyer_share",
        "pds_ration_ratio", "avg_family_size", "irrigated_farm_ratio",
    ]
    b_merged = b_sub.merge(sub[v_cov_cols], on=["village_id", "year_month", "product_group"], how="left")
    X_brand = _prepare_frame(b_merged, schema["brand_feature_cols"], schema["brand_cat_cols"])
    b_merged["raw_pred"] = np.clip(bundle["brand_model"].predict(X_brand), 1e-4, None)
    b_merged["pred_brand_share"] = (
        b_merged["raw_pred"] / b_merged.groupby("product_group")["raw_pred"].transform("sum")
    )

    items: list[dict[str, Any]] = []
    for _, row in sub.iterrows():
        pg = str(row["product_group"])
        tot_q = float(row["pred_qty"])
        flex_q = float(row["pred_flex_qty"])
        pool_tiers = get_dynamic_tiers_for_pool(pg)

        tier_info = None
        q1_threshold = 60.0
        if pool_tiers:
            cur_p = unit_price(pool_tiers, tot_q)
            nq, npz = next_tier(pool_tiers, tot_q)
            rem = round(max(0.0, nq - tot_q), 1) if nq is not None else None
            if len(pool_tiers) > 1:
                q1_threshold = float(pool_tiers[1]["from_qty"])
            tier_info = {
                "current_unit_price": cur_p,
                "next_tier_qty": nq,
                "next_tier_price": npz,
                "remaining_to_next_tier": rem,
                "can_bridge_with_flex": bool(rem is not None and rem > 0 and flex_q >= rem),
                "tiers": pool_tiers,
            }

        pg_brands = b_merged[b_merged["product_group"] == pg].copy()
        brands_out: list[dict[str, Any]] = []
        if not pg_brands.empty:
            max_share = float(pg_brands["pred_brand_share"].max())
            for _, brow in pg_brands.iterrows():
                b_share = float(brow["pred_brand_share"])
                b_qty = round(b_share * tot_q, 1)
                piggyback = bool(tot_q > 0 and b_qty < q1_threshold and b_share < max_share)
                brands_out.append({
                    "catalogue_id": str(brow["catalogue_id"]),
                    "brand": str(brow["brand"]),
                    "brand_tier": str(brow["brand_tier"]),
                    "pred_brand_share": round(b_share, 4),
                    "pred_brand_qty": b_qty,
                    "co_load_piggyback": piggyback,
                })

        items.append({
            "product_group": pg,
            "unit": str(row["unit"]),
            "pool_cadence": str(row["pool_cadence"]),
            "pool_window_days": int(row["pool_window_days"]),
            "pre_order_lead_days": int(row["pre_order_lead_days"]),
            "pred_active_prob": float(row["pred_active_prob"]),
            "pred_qty": tot_q,
            "pred_flex_share": float(row["pred_flex_share"]),
            "pred_flex_qty": flex_q,
            "dynamic_tier_status": tier_info,
            "brands": brands_out,
        })

    return {
        "village_id": resolved_vid,
        "village_name": resolved_vname,
        "village_type": str(sub["village_type"].iloc[0]),
        "verified_households": int(sub["verified_households"].iloc[0]),
        "year_month": target_ym,
        "model": "villora_lightgbm",
        "forecasts": items,
    }
