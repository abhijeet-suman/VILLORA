# VILLORA / Halli Santhe — Cold-Start ML & Dynamic Tier Pricing Handoff

**Target Repository:** `https://github.com/FaizanKhan2910/VILLORA.git`  
**Package:** `logic_ml_model/` (21 files, ~6.4 MB total — GitHub-safe, ready to zip & merge)  
**District Focus:** Kolar, Karnataka (aligned 1-to-1 with `villora-backend/app/seed.py` 16 SKUs / 13 `product_group`s)

---

## 1. Exact Contents of This Zip (`logic_ml_model/`)

Every file in this folder is lightweight and safe to commit directly into `villora-backend/ml/` in the `VILLORA` repository:

| Path Inside `logic_ml_model/` | Size | Purpose |
|---|---:|---|
| `VILLORA_ML_PRICING_HANDOFF.md` | ~9 KB | This architecture, model, and conflict-free merge guide |
| `dynamic_price_tiers.json` | 3.9 KB | Pre-computed logistics-cliff dynamic `price_tiers` for Sunflower Oil, Rice, and Ragi |
| `dynamic_tier_engine.py` | 12.7 KB | Computes dynamic tiers from Agmarknet + DoCA spreads using PAVA + 1D DP |
| `generate_halli_santhe_data.py` | 33.6 KB | Generates calibrated Kolar households, orders, forecast, and N-brand datasets |
| `train_villora_lightgbm.py` | 12.5 KB | Trains 4 LightGBM models (GroupKFold CV + 2-stage hurdle, `--device auto/cuda/cpu`) |
| `train_villora_cuda.py` | 8.9 KB | Trains 4 XGBoost models natively on NVIDIA CUDA (`tree_method="hist"`, `device="cuda"`) |
| `synthetic_households.csv` | 173 KB | 1,210 Kolar households (8 train + 2 held-out cold-start test villages) |
| `village_monthly_forecast_dataset.csv` | 1.50 MB | 3,120 rows (`10 villages × 24 months × 13 product_groups`, 63 cols) |
| `village_month_brand_dataset.csv` | 611 KB | 3,840 rows (long-format variable-$N$ brand share dataset, 23 cols) |
| `models/villora_lightgbm/active_hurdle_clf.txt` | 133 KB | LightGBM Stage-A hurdle classifier $P(\text{total\_qty} > 0)$ |
| `models/villora_lightgbm/demand_model.txt` | 923 KB | LightGBM Stage-B conditional `log1p(total_qty)` regressor |
| `models/villora_lightgbm/flex_model.txt` | 513 KB | LightGBM switchable `flex_share` regressor |
| `models/villora_lightgbm/brand_model.txt` | 526 KB | LightGBM variable-$N$ `brand_share` allocator |
| `models/villora_lightgbm/feature_schema.json` | 1.8 KB | Exact feature & categorical column schema for LightGBM inference |
| `models/villora_lightgbm/metrics.json` | 2.0 KB | Held-out cold-start test metrics (`WAPE 7.62%`, `RMSLE 0.1511`) |
| `models/villora_cuda/active_hurdle_clf.json` | 119 KB | XGBoost CUDA Stage-A hurdle classifier |
| `models/villora_cuda/demand_model.json` | 1.31 MB | XGBoost CUDA Stage-B demand regressor (`RMSLE 0.1163`) |
| `models/villora_cuda/flex_model.json` | 370 KB | XGBoost CUDA `flex_share` regressor |
| `models/villora_cuda/brand_model.json` | 407 KB | XGBoost CUDA variable-$N$ `brand_share` allocator |
| `models/villora_cuda/feature_schema.json` | 3.5 KB | Exact feature & categorical category lists for XGBoost inference |
| `models/villora_cuda/metrics.json` | 0.3 KB | Held-out cold-start test metrics (`WAPE 7.77%`, `RMSLE 0.1163`) |

*(Note: Raw public archives—MoSPI `HCES_Data_2023-24_Csv/` ~3.5 GB, `mandi_daily_*.parquet` ~147 MB, `wfp_food_prices_ind.csv` ~26 MB, and `synthetic_orders.csv` ~24 MB—are intentionally excluded so this zip stays ~6.4 MB and under GitHub's 100 MB file limit. All pre-trained models, schemas, and CSV outputs are already included.)*

---

## 2. What Was Implemented & What It Does

### A. Empirically Grounded Kolar Data Generator (`generate_halli_santhe_data.py`)
- **Demographics & PDS (`HCES 2023–24`):** Uses Kolar District (`District=27`) household size distribution (`mean ~4.37`), Rural Karnataka (`n=6,728`) PDS/Anna Bhagya 30-day participation (`91%`, cutting open-market rice/ragi by `65%`), and per-capita baselines (`8.05 kg` cereals, `0.85 kg` pulses, `0.90 L` oil).
- **Kolar Farm & Dairy Structure (`agriwelfare.gov.in` / `kolar.nic.in`):** `~62.4%` marginal holdings, `~31.7%` borewell-irrigated farms (driving Kharif `May–Jun` + irrigated Rabi `Sep–Oct` fertilizer spikes), and `cattle_count` driving biweekly cattle feed.
- **Real Kolar Weather (`NASA POWER`):** Uses daily Kolar (`13.13°N, 78.13°E`) precipitation (`PRECTOTCORR`) and soil wetness (`GWETTOP`) from `2025-01` to `2026-11`.
- **Full Karnataka Festival Calendar & Carryover:** Models Makara Sankranti, Maha Shivaratri, Ugadi, Basava Jayanti/Akshaya Tritiya, Varamahalakshmi, Gowri–Ganesha, Mysuru Dasara, Deepavali (including Oct 20, 2025 → Nov 8, 2026 shift and Dec spillover), plus multi-category pantry carryover damping.
- **Real 2025–2026 Kolar Prices:** Retail (`shop_price`) and tiered wholesale rates grounded in Kolar/Bangarpet/Malur APMC, Mandya APMC, and Nov 2026 KMF Nandini revisions.

### B. Cold-Start Demand & Multi-Brand Pooling Models (`train_villora_lightgbm.py` / `train_villora_cuda.py`)
Predicts Day-1 demand for newly onboarded villages **with zero order history**, evaluated strictly out-of-sample on 2 held-out Kolar test villages (`Tekal_Dry` & `Bethamangala_Dairy`):
1. **Stage-A Hurdle Classifier (`active_hurdle_clf`):** Predicts $P(\text{total\_qty} > 0)$ so seasonal fertilizers (`urea-fertiliser`, `dap-fertiliser`) are cleanly gated off in non-sowing months.
2. **Stage-B Demand Regressor (`demand_model`):** Predicts `log1p(total_qty)` using 4-fold `GroupKFold(groups=village_id)` early stopping (`opt_iters = 306` LightGBM / `346` XGBoost).
3. **Flexible Share Regressor (`flex_model`):** Predicts `flex_share` (switchable volume) to power Tier-Cliff Merging nudges.
4. **Variable-$N$ Brand Allocator (`brand_model`):** Scores any number of brands $N$ per `product_group` and normalizes shares to sum to `1.0`.
5. **Co-Load Piggyback Flag:** Marks minority brands where `pred_brand_qty < q1` (Tier-1 break-even threshold from `dynamic_price_tiers.json`) as `co_load_piggyback = True` so they share the majority brand's truck without standalone vehicle surcharges.

**Observed Out-of-Sample Accuracy:**
- **LightGBM (`models/villora_lightgbm/`):** `WAPE = 7.62%`, `RMSLE = 0.1511`, `MAE = 23.45`, `Flex Share MAE = 0.0170`, `Brand Share MAE = 0.0224`.
- **XGBoost CUDA (`models/villora_cuda/`):** `WAPE = 7.77%`, `RMSLE = 0.1163`, `MAE = 23.92`, `Non-zero MAPE = 8.71%`, `Flex Share MAE = 0.0163`, `Brand Share MAE = 0.0218`.

### C. Logistics-Cliff-Aware Dynamic Tier Engine (`dynamic_tier_engine.py` → `dynamic_price_tiers.json`)
Replaces static `[50, 150, 300]` tiers with real Kolar market & transport physics:
1. **30-Day Rolling Spread ($S$):** Computes $S = P_{\text{retail}} - P_{\text{wholesale}}$ from Agmarknet (`₹/Quintal → ₹/kg`) and DoCA/WFP (`₹/kg`, with `0.91 kg/L` density for sunflower oil).
2. **Landed Unit Cost Curve $c(q)$:** Combines wholesale margin unlock (`25% → 55% → 80%` of $S$), master-carton/sack rounding penalties (`12 L` oil cartons, `25 kg` rice sacks, `50 kg` ragi sacks), and Karnataka LCV payload cliffs (Piaggio Ape `500 kg @ ₹800`, Tata Ace `750 kg @ ₹1,200`, Bolero Pickup `1,500 kg @ ₹2,000`).
3. **Isotonic Regression (PAVA) + 1D Dynamic Programming:** Guarantees monotonically non-increasing unit prices and extracts optimal $K=3$ pack-aligned breakpoints (`[60, 156, 312]` for Sunflower Oil; `[75, 200, 325]` for Rice; `[100, 200, 350]` for Ragi).

---

## 3. How to Merge Into `VILLORA` Without Conflicts

Because `VILLORA` currently has **no `villora-backend/ml/` directory**, unzipping `logic_ml_model` into `villora-backend/ml/` guarantees **zero file-level Git merge conflicts** with `main`.

### Step-by-Step Merge Workflow
```bash
# 1. Clone and create an isolated feature branch from latest main
git clone https://github.com/FaizanKhan2910/VILLORA.git
cd VILLORA
git checkout main
git pull origin main
git checkout -b feat/ml-coldstart-dynamic-tiers

# 2. Unzip logic_ml_model.zip into villora-backend/ml/
mkdir -p villora-backend/ml
unzip /path/to/logic_ml_model.zip -d villora-backend/ml/

# 3. Keep ML dependencies separate so existing villora-backend/requirements.txt is untouched
cat << 'EOF' > villora-backend/ml/requirements-ml.txt
numpy>=1.26
pandas>=2.2
scikit-learn>=1.5
lightgbm>=4.5
xgboost>=2.1
EOF

# 4. Commit and push cleanly
git add villora-backend/ml/
git commit -m "feat(ml): add Kolar cold-start demand models and dynamic tier pricing engine"
git push -u origin feat/ml-coldstart-dynamic-tiers
```

### Non-Breaking Backend Integration (Phase 2 — After PR Merge)
Once merged into `main`, the backend team can wire it into `VILLORA` in two small, optional edits:
1. **`villora-backend/app/services/catalog.py`:** Load `villora-backend/ml/dynamic_price_tiers.json` in `_default_tiers()` (falling back to existing static tiers if a product group isn't listed) and optionally vary `closes_at` by `pool_window_days`.
2. **New `villora-backend/app/routes_forecast.py`:** Expose `GET /api/forecast/{village_id}` loading `villora-backend/ml/models/villora_lightgbm/*.txt` (or `models/villora_cuda/*.json`) for the Supplier Pre-Auction Breakdown and Tier-Cliff Nudge targets.

*(Note: If re-running `train_villora_lightgbm.py` or `train_villora_cuda.py` inside `villora-backend/ml/`, update `DATA_DIR = Path(".")` or place the 3 CSVs under `data/generated/`.)*
