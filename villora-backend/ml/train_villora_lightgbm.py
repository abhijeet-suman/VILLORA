"""Train LightGBM cold-start forecasting & multi-brand pooling models for VILLORA.

Upgrades:
  - GroupKFold(n_splits=4) by village_id with early stopping to prevent village overfitting.
  - Two-stage hurdle (LGBMClassifier P(active) * conditional LGBMRegressor) for zero-inflated
    seasonal agri-inputs (urea-fertiliser, dap-fertiliser) alongside steady monthly staples.
  - Co-load piggyback detection for minority brands sharing majority-brand truck transport.
"""

import argparse
import json
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupKFold

DATA_DIR = Path("data/generated")
OUT_DIR = Path("models/villora_lightgbm")

CAT_COLS_DEMAND = ["village_type", "product_group", "pool_cadence"]
DROP_COLS_DEMAND = {
    "village_id", "village_name", "state", "district", "taluk", "split",
    "year_month", "month_idx", "unit",
    "total_qty", "participating_hh", "flex_qty", "flex_share",
    "total_retail_value_inr", "total_wholesale_value_inr", "total_village_savings_inr",
    "avg_retail_rate_inr", "avg_wholesale_rate_inr", "wholesale_discount_pct",
}


def resolve_device(requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    try:
        lgb.LGBMRegressor(n_estimators=1, device="cuda", verbose=-1).fit(
            np.array([[0.0], [1.0]]), np.array([0.0, 1.0])
        )
        return "cuda"
    except Exception as exc:
        if requested == "cuda":
            print(f"[WARN] CUDA requested but unavailable in this LightGBM build ({exc}); falling back to CPU.")
        return "cpu"


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_pred = np.clip(y_pred, 0.0, None)
    rmsle = float(root_mean_squared_error(np.log1p(y_true), np.log1p(y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    wape = float(np.sum(np.abs(y_true - y_pred)) / max(np.sum(y_true), 1e-9) * 100.0)
    nz = y_true > 0
    mape_nz = float(np.mean(np.abs(y_true[nz] - y_pred[nz]) / y_true[nz]) * 100.0) if nz.any() else 0.0
    return {"rmsle": round(rmsle, 4), "mae": round(mae, 2), "wape_pct": round(wape, 2), "mape_nonzero_pct": round(mape_nz, 2)}


def prepare_demand_features(df: pd.DataFrame, feature_cols: list[str] | None = None):
    if feature_cols is None:
        feature_cols = [c for c in df.columns if c not in DROP_COLS_DEMAND]
    X = df[feature_cols].copy()
    for c in CAT_COLS_DEMAND:
        if c in X.columns:
            X[c] = X[c].astype("category")
    for c in X.select_dtypes(include="bool").columns:
        X[c] = X[c].astype(int)
    return X, feature_cols


def tune_best_iterations_group_cv(X: pd.DataFrame, y_log: np.ndarray, groups: np.ndarray, device: str) -> int:
    """Use 4-fold GroupKFold by village_id with early stopping to find optimal n_estimators."""
    gkf = GroupKFold(n_splits=4)
    best_iters = []
    for tr_idx, va_idx in gkf.split(X, y_log, groups=groups):
        m = lgb.LGBMRegressor(
            n_estimators=800,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=15,
            subsample=0.85,
            colsample_bytree=0.85,
            device=device,
            random_state=42,
            verbose=-1,
        )
        m.fit(
            X.iloc[tr_idx], y_log[tr_idx],
            eval_set=[(X.iloc[va_idx], y_log[va_idx])],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        best_iters.append(m.best_iteration_ or 250)
    return int(np.median(best_iters))


def train_demand_and_flex(fc_df: pd.DataFrame, device: str = "cpu") -> dict:
    train_df = fc_df[fc_df["split"] == "train"].copy()
    test_df = fc_df[fc_df["split"] == "test"].copy()

    X_train, feature_cols = prepare_demand_features(train_df)
    X_test, _ = prepare_demand_features(test_df, feature_cols)

    # 1. Stage-A Hurdle Classifier: P(total_qty > 0)
    y_active_tr = (train_df["total_qty"].values > 0).astype(int)
    active_clf = lgb.LGBMClassifier(
        n_estimators=150, learning_rate=0.05, num_leaves=15, min_child_samples=10,
        device=device, random_state=42, verbose=-1,
    )
    active_clf.fit(X_train, y_active_tr)

    # 2. Stage-B Conditional Demand Regressor on active rows with GroupKFold-tuned n_estimators
    nz_train = train_df["total_qty"].values > 0
    X_nz = X_train[nz_train].reset_index(drop=True)
    y_nz_log = np.log1p(train_df.loc[nz_train, "total_qty"].values)
    groups_nz = train_df.loc[nz_train, "village_id"].values
    opt_iters = tune_best_iterations_group_cv(X_nz, y_nz_log, groups_nz, device)

    demand_model = lgb.LGBMRegressor(
        n_estimators=opt_iters,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=15,
        subsample=0.85,
        colsample_bytree=0.85,
        device=device,
        random_state=42,
        verbose=-1,
    )
    demand_model.fit(X_nz, y_nz_log)

    p_active_test = active_clf.predict_proba(X_test)[:, 1]
    raw_qty_test = np.clip(np.expm1(demand_model.predict(X_test)), 0.0, None)
    pred_test_qty = np.where(p_active_test >= 0.5, raw_qty_test, 0.0)

    y_test_raw = test_df["total_qty"].values
    overall_metrics = compute_metrics(y_test_raw, pred_test_qty)

    test_eval = test_df[["product_group", "total_qty"]].copy()
    test_eval["pred_qty"] = pred_test_qty
    by_group = {
        pg: compute_metrics(grp["total_qty"].values, grp["pred_qty"].values)
        for pg, grp in test_eval.groupby("product_group")
    }

    # 3. Flexible Share Model
    nz_test = test_df["total_qty"].values > 0
    flex_model = lgb.LGBMRegressor(
        n_estimators=220, learning_rate=0.04, num_leaves=23, min_child_samples=15,
        device=device, random_state=42, verbose=-1,
    )
    flex_model.fit(X_nz, train_df.loc[nz_train, "flex_share"].values)
    pred_flex_share = np.clip(flex_model.predict(X_test[nz_test]), 0.0, 1.0)
    flex_mae = float(mean_absolute_error(test_df.loc[nz_test, "flex_share"].values, pred_flex_share))

    active_clf.booster_.save_model(str(OUT_DIR / "active_hurdle_clf.txt"))
    demand_model.booster_.save_model(str(OUT_DIR / "demand_model.txt"))
    flex_model.booster_.save_model(str(OUT_DIR / "flex_model.txt"))

    return {
        "feature_cols": feature_cols,
        "group_cv_opt_iters": opt_iters,
        "demand_overall_test": overall_metrics,
        "demand_by_product_group_test": by_group,
        "flex_share_test_mae": round(flex_mae, 4),
        "active_clf": active_clf,
        "demand_model": demand_model,
        "flex_model": flex_model,
    }


def train_brand_allocator(fc_df: pd.DataFrame, bl_df: pd.DataFrame, device: str = "cpu") -> dict:
    v_cols = [
        "village_id", "year_month", "product_group",
        "budget_tier_share", "premium_tier_share", "flex_buyer_share",
        "pds_ration_ratio", "avg_family_size", "irrigated_farm_ratio",
    ]
    merged = bl_df.merge(fc_df[v_cols], on=["village_id", "year_month", "product_group"], how="left")
    active = merged[merged["total_qty"] > 0].copy()

    cat_cols = ["village_type", "product_group", "pool_cadence", "catalogue_id", "brand", "brand_tier"]
    feat_cols = cat_cols + [
        "month", "is_festival", "festival_multiplier", "retail_rate_inr",
        "budget_tier_share", "premium_tier_share", "flex_buyer_share",
        "pds_ration_ratio", "avg_family_size", "irrigated_farm_ratio",
    ]

    train_b = active[active["split"] == "train"].copy()
    test_b = active[active["split"] == "test"].copy()

    X_tr = train_b[feat_cols].copy()
    X_te = test_b[feat_cols].copy()
    for c in cat_cols:
        X_tr[c] = X_tr[c].astype("category")
        X_te[c] = X_te[c].astype("category")

    brand_model = lgb.LGBMRegressor(
        n_estimators=220, learning_rate=0.04, num_leaves=23, min_child_samples=10,
        device=device, random_state=42, verbose=-1,
    )
    brand_model.fit(X_tr, train_b["brand_share"].values)

    raw_pred = np.clip(brand_model.predict(X_te), 1e-4, None)
    test_b["raw_pred"] = raw_pred
    test_b["pred_brand_share"] = test_b["raw_pred"] / test_b.groupby(["village_id", "year_month", "product_group"])["raw_pred"].transform("sum")
    brand_mae = float(mean_absolute_error(test_b["brand_share"].values, test_b["pred_brand_share"].values))

    brand_model.booster_.save_model(str(OUT_DIR / "brand_model.txt"))
    return {"brand_feat_cols": feat_cols, "brand_cat_cols": cat_cols, "brand_share_test_mae": round(brand_mae, 4), "brand_model": brand_model, "test_brand_df": test_b}


def print_pre_auction_preview(fc_df: pd.DataFrame, demand_res: dict, brand_res: dict):
    sub = fc_df[(fc_df["village_name"] == "Tekal_Dry") & (fc_df["year_month"] == "2026-11")].copy()
    X_sub, _ = prepare_demand_features(sub, demand_res["feature_cols"])
    p_act = demand_res["active_clf"].predict_proba(X_sub)[:, 1]
    raw_q = np.clip(np.expm1(demand_res["demand_model"].predict(X_sub)), 0.0, None)
    sub["pred_qty"] = np.where(p_act >= 0.5, raw_q, 0.0).round(1)
    sub["pred_flex_share"] = np.clip(demand_res["flex_model"].predict(X_sub), 0.0, 1.0)
    sub["pred_flex_qty"] = (sub["pred_qty"] * sub["pred_flex_share"]).round(1)

    print("\n=== Cold-Start Pre-Auction Preview: Tekal_Dry (Held-Out Test Village, 2026-11 Diwali) ===")
    print(sub[["product_group", "unit", "pool_cadence", "total_qty", "pred_qty", "pred_flex_qty"]].to_string(index=False))

    tb = brand_res["test_brand_df"]
    oil_b = tb[(tb["village_name"] == "Tekal_Dry") & (tb["year_month"] == "2026-11") & (tb["product_group"] == "cooking-oil")].copy()
    if not oil_b.empty:
        oil_tot = float(sub.loc[sub["product_group"] == "cooking-oil", "pred_qty"].iloc[0])
        oil_b["pred_brand_qty"] = (oil_b["pred_brand_share"] * oil_tot).round(1)
        tiers_path = DATA_DIR / "dynamic_price_tiers.json"
        q1_oil = 60.0
        if tiers_path.exists():
            tiers_data = json.loads(tiers_path.read_text(encoding="utf-8"))
            q1_oil = float(tiers_data["sunflower_oil"]["price_tiers"][1]["from_qty"])
        max_share = oil_b["pred_brand_share"].max()
        oil_b["co_load_piggyback"] = (oil_b["pred_brand_qty"] < q1_oil) & (oil_b["pred_brand_share"] < max_share)
        print(f"\nCooking-Oil Brand Split & Co-Load Piggyback (Tekal_Dry, 2026-11, q1={q1_oil}L):")
        print(oil_b[["brand", "brand_share", "pred_brand_share", "pred_brand_qty", "co_load_piggyback"]].round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train VILLORA LightGBM cold-start models.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Training device (auto tries cuda then cpu).")
    args = parser.parse_args()

    device = resolve_device(args.device)
    print(f"Training LightGBM on device={device}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fc_df = pd.read_csv(DATA_DIR / "village_monthly_forecast_dataset.csv")
    bl_df = pd.read_csv(DATA_DIR / "village_month_brand_dataset.csv")

    demand_res = train_demand_and_flex(fc_df, device=device)
    brand_res = train_brand_allocator(fc_df, bl_df, device=device)

    metrics = {
        "group_cv_opt_iters": demand_res["group_cv_opt_iters"],
        "demand_overall_test": demand_res["demand_overall_test"],
        "demand_by_product_group_test": demand_res["demand_by_product_group_test"],
        "flex_share_test_mae": demand_res["flex_share_test_mae"],
        "brand_share_test_mae": brand_res["brand_share_test_mae"],
    }
    schema = {
        "demand_feature_cols": demand_res["feature_cols"],
        "demand_cat_cols": CAT_COLS_DEMAND,
        "brand_feature_cols": brand_res["brand_feat_cols"],
        "brand_cat_cols": brand_res["brand_cat_cols"],
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (OUT_DIR / "feature_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

    print(f"=== Held-Out Cold-Start Test Metrics (GroupKFold opt_iters={metrics['group_cv_opt_iters']}) ===")
    print("Overall Demand:", metrics["demand_overall_test"])
    print("Flex Share MAE:", metrics["flex_share_test_mae"])
    print("Brand Share MAE:", metrics["brand_share_test_mae"])
    print("\nPer Product Group:")
    for pg, m in metrics["demand_by_product_group_test"].items():
        print(f"  {pg:20s} -> {m}")

    print_pre_auction_preview(fc_df, demand_res, brand_res)
