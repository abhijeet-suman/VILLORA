"""Train VILLORA cold-start forecasting & multi-brand models genuinely on CUDA (RTX 2050).

Uses XGBoost 3.2.0 (`tree_method="hist"`, `device="cuda"`, `enable_categorical=True`):
  1. active_hurdle_clf.json: P(total_qty > 0) classifier
  2. demand_model.json:      Conditional log1p(total_qty) regressor (GroupKFold tuned)
  3. flex_model.json:        Switchable flex_share regressor
  4. brand_model.json:       Variable-N brand_share allocator
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupKFold

DATA_DIR = Path("data/generated")
OUT_DIR = Path("models/villora_cuda")

CAT_COLS_DEMAND = ["village_type", "product_group", "pool_cadence"]
DROP_COLS_DEMAND = {
    "village_id", "village_name", "state", "district", "taluk", "split",
    "year_month", "month_idx", "unit",
    "total_qty", "participating_hh", "flex_qty", "flex_share",
    "total_retail_value_inr", "total_wholesale_value_inr", "total_village_savings_inr",
    "avg_retail_rate_inr", "avg_wholesale_rate_inr", "wholesale_discount_pct",
}


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_pred = np.clip(y_pred, 0.0, None)
    rmsle = float(root_mean_squared_error(np.log1p(y_true), np.log1p(y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    wape = float(np.sum(np.abs(y_true - y_pred)) / max(np.sum(y_true), 1e-9) * 100.0)
    nz = y_true > 0
    mape_nz = float(np.mean(np.abs(y_true[nz] - y_pred[nz]) / y_true[nz]) * 100.0) if nz.any() else 0.0
    return {"rmsle": round(rmsle, 4), "mae": round(mae, 2), "wape_pct": round(wape, 2), "mape_nonzero_pct": round(mape_nz, 2)}


def prepare_demand_features(df: pd.DataFrame, feature_cols: list[str] | None = None, cat_categories: dict | None = None):
    if feature_cols is None:
        feature_cols = [c for c in df.columns if c not in DROP_COLS_DEMAND]
    X = df[feature_cols].copy()
    if cat_categories is None:
        cat_categories = {c: sorted(X[c].astype(str).unique().tolist()) for c in CAT_COLS_DEMAND if c in X.columns}
    for c, cats in cat_categories.items():
        X[c] = pd.Categorical(X[c].astype(str), categories=cats)
    for c in X.select_dtypes(include="bool").columns:
        X[c] = X[c].astype(int)
    return X, feature_cols, cat_categories


def tune_best_iterations_group_cv(X: pd.DataFrame, y_log: np.ndarray, groups: np.ndarray) -> int:
    gkf = GroupKFold(n_splits=4)
    best_iters = []
    for tr_idx, va_idx in gkf.split(X, y_log, groups=groups):
        m = xgb.XGBRegressor(
            n_estimators=800,
            learning_rate=0.04,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.85,
            tree_method="hist",
            device="cuda",
            enable_categorical=True,
            early_stopping_rounds=35,
            random_state=42,
        )
        m.fit(X.iloc[tr_idx], y_log[tr_idx], eval_set=[(X.iloc[va_idx], y_log[va_idx])], verbose=False)
        best_iters.append((m.best_iteration or 250) + 1)
    return int(np.median(best_iters))


def train_demand_and_flex(fc_df: pd.DataFrame) -> dict:
    train_df = fc_df[fc_df["split"] == "train"].copy()
    test_df = fc_df[fc_df["split"] == "test"].copy()

    X_train, feature_cols, cat_cats = prepare_demand_features(train_df)
    X_test, _, _ = prepare_demand_features(test_df, feature_cols, cat_cats)

    y_active_tr = (train_df["total_qty"].values > 0).astype(int)
    active_clf = xgb.XGBClassifier(
        n_estimators=150, learning_rate=0.05, max_depth=4,
        tree_method="hist", device="cuda", enable_categorical=True, random_state=42,
    )
    active_clf.fit(X_train, y_active_tr)

    nz_train = train_df["total_qty"].values > 0
    X_nz = X_train[nz_train].reset_index(drop=True)
    y_nz_log = np.log1p(train_df.loc[nz_train, "total_qty"].values)
    groups_nz = train_df.loc[nz_train, "village_id"].values
    opt_iters = tune_best_iterations_group_cv(X_nz, y_nz_log, groups_nz)

    demand_model = xgb.XGBRegressor(
        n_estimators=opt_iters, learning_rate=0.04, max_depth=5,
        subsample=0.85, colsample_bytree=0.85,
        tree_method="hist", device="cuda", enable_categorical=True, random_state=42,
    )
    demand_model.fit(X_nz, y_nz_log)

    p_active_test = active_clf.predict_proba(X_test)[:, 1]
    raw_qty_test = np.clip(np.expm1(demand_model.predict(X_test)), 0.0, None)
    pred_test_qty = np.where(p_active_test >= 0.5, raw_qty_test, 0.0)
    overall_metrics = compute_metrics(test_df["total_qty"].values, pred_test_qty)

    nz_test = test_df["total_qty"].values > 0
    flex_model = xgb.XGBRegressor(
        n_estimators=220, learning_rate=0.04, max_depth=4,
        tree_method="hist", device="cuda", enable_categorical=True, random_state=42,
    )
    flex_model.fit(X_nz, train_df.loc[nz_train, "flex_share"].values)
    pred_flex_share = np.clip(flex_model.predict(X_test[nz_test]), 0.0, 1.0)
    flex_mae = float(mean_absolute_error(test_df.loc[nz_test, "flex_share"].values, pred_flex_share))

    active_clf.save_model(str(OUT_DIR / "active_hurdle_clf.json"))
    demand_model.save_model(str(OUT_DIR / "demand_model.json"))
    flex_model.save_model(str(OUT_DIR / "flex_model.json"))

    return {
        "feature_cols": feature_cols,
        "cat_categories": cat_cats,
        "group_cv_opt_iters": opt_iters,
        "demand_overall_test": overall_metrics,
        "flex_share_test_mae": round(flex_mae, 4),
    }


def train_brand_allocator(fc_df: pd.DataFrame, bl_df: pd.DataFrame) -> dict:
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
    cat_cats = {c: sorted(train_b[c].astype(str).unique().tolist()) for c in cat_cols}

    X_tr = train_b[feat_cols].copy()
    X_te = test_b[feat_cols].copy()
    for c, cats in cat_cats.items():
        X_tr[c] = pd.Categorical(X_tr[c].astype(str), categories=cats)
        X_te[c] = pd.Categorical(X_te[c].astype(str), categories=cats)

    brand_model = xgb.XGBRegressor(
        n_estimators=220, learning_rate=0.04, max_depth=4,
        tree_method="hist", device="cuda", enable_categorical=True, random_state=42,
    )
    brand_model.fit(X_tr, train_b["brand_share"].values)

    raw_pred = np.clip(brand_model.predict(X_te), 1e-4, None)
    test_b["raw_pred"] = raw_pred
    test_b["pred_brand_share"] = test_b["raw_pred"] / test_b.groupby(["village_id", "year_month", "product_group"])["raw_pred"].transform("sum")
    brand_mae = float(mean_absolute_error(test_b["brand_share"].values, test_b["pred_brand_share"].values))

    brand_model.save_model(str(OUT_DIR / "brand_model.json"))
    return {"brand_feat_cols": feat_cols, "brand_cat_categories": cat_cats, "brand_share_test_mae": round(brand_mae, 4)}


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fc_df = pd.read_csv(DATA_DIR / "village_monthly_forecast_dataset.csv")
    bl_df = pd.read_csv(DATA_DIR / "village_month_brand_dataset.csv")

    print("Training VILLORA models on CUDA (NVIDIA RTX 2050, XGBoost tree_method=hist, device=cuda)...")
    demand_res = train_demand_and_flex(fc_df)
    brand_res = train_brand_allocator(fc_df, bl_df)

    metrics = {
        "device": "cuda (NVIDIA GeForce RTX 2050)",
        "framework": f"xgboost {xgb.__version__}",
        "group_cv_opt_iters": demand_res["group_cv_opt_iters"],
        "demand_overall_test": demand_res["demand_overall_test"],
        "flex_share_test_mae": demand_res["flex_share_test_mae"],
        "brand_share_test_mae": brand_res["brand_share_test_mae"],
    }
    schema = {
        "demand_feature_cols": demand_res["feature_cols"],
        "demand_cat_categories": demand_res["cat_categories"],
        "brand_feature_cols": brand_res["brand_feat_cols"],
        "brand_cat_categories": brand_res["brand_cat_categories"],
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (OUT_DIR / "feature_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

    print("=== CUDA Training Complete ===")
    print(json.dumps(metrics, indent=2))
