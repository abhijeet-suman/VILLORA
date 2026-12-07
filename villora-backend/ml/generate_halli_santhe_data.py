"""Empirically calibrated synthetic dataset generator for VILLORA / Halli Santhe (Kolar, Karnataka).

Upgrades over v1:
1. Full 1-to-1 alignment with VILLORA's 16 SKUs across 13 product_groups (seed.py):
   cooking-oil, sona-masoori-rice, toor-dal, ragi, sugar, jaggery, iodised-salt,
   urea-fertiliser, dap-fertiliser, cattle-feed, milk, tomatoes, bathing-soap.
2. Real Kolar district villages (seed.py BASE_VILLAGE_DOCS + Kolar taluks), 8 train + 2 test.
3. Explicit Retailer Rate (shop_price) & Wholesaler Rate (tier-based bulk rate) per SKU,
   driving price-elastic participation, household savings, and brand-switching propensity.
4. Multi-category pantry carryover (oil, rice, ragi, salt, soap) + full Karnataka festival calendar.
"""

from pathlib import Path
import numpy as np
import pandas as pd

np.random.seed(42)

# ==============================================================================
# 1. KOLAR DISTRICT VILLAGES (Aligned with VILLORA seed.py + 8 Train / 2 Test)
# ==============================================================================
VILLAGES = [
    {"village_id": "v_01", "name": "Chinnapura", "state": "Karnataka", "district": "Kolar", "taluk": "Kolar", "village_type": "dry_farming", "n_hh": 130, "split": "train"},
    {"village_id": "v_02", "name": "Hosahalli", "state": "Karnataka", "district": "Kolar", "taluk": "Mulbagal", "village_type": "dry_farming", "n_hh": 115, "split": "train"},
    {"village_id": "v_03", "name": "Kodigehalli", "state": "Karnataka", "district": "Kolar", "taluk": "Kolar", "village_type": "mixed", "n_hh": 110, "split": "train"},
    {"village_id": "v_04", "name": "Vemagal", "state": "Karnataka", "district": "Kolar", "taluk": "Kolar", "village_type": "horticulture", "n_hh": 140, "split": "train"},
    {"village_id": "v_05", "name": "Narsapur", "state": "Karnataka", "district": "Kolar", "taluk": "Kolar", "village_type": "dairy", "n_hh": 120, "split": "train"},
    {"village_id": "v_06", "name": "Srinivaspur_N", "state": "Karnataka", "district": "Kolar", "taluk": "Srinivaspur", "village_type": "horticulture", "n_hh": 135, "split": "train"},
    {"village_id": "v_07", "name": "Malur_South", "state": "Karnataka", "district": "Kolar", "taluk": "Malur", "village_type": "mixed", "n_hh": 125, "split": "train"},
    {"village_id": "v_08", "name": "Bangarapet_W", "state": "Karnataka", "district": "Kolar", "taluk": "Bangarapet", "village_type": "dairy", "n_hh": 105, "split": "train"},
    # Held-out cold-start test villages
    {"village_id": "v_09", "name": "Tekal_Dry", "state": "Karnataka", "district": "Kolar", "taluk": "Malur", "village_type": "dry_farming", "n_hh": 118, "split": "test"},
    {"village_id": "v_10", "name": "Bethamangala_Dairy", "state": "Karnataka", "district": "Kolar", "taluk": "Bangarapet", "village_type": "dairy", "n_hh": 112, "split": "test"},
]

# ==============================================================================
# 2. VILLORA 16-SKU CATALOG WITH RETAILER & WHOLESALER RATES (INR/UNIT)
# ==============================================================================
# Wholesale tiers: (min_qty, wholesale_rate). Retail rate matches VILLORA seed.py shop_price.
PRODUCTS = {
    "cooking-oil": {
        "unit": "litre",
        "archetype": "kitchen_carryover",
        "base_per_capita": 0.90,
        "carryover_threshold": 5.5,
        "is_substitutable": True,
        "pool_cadence": "monthly",
        "pool_window_days": 10,
        "pre_order_lead_days": 5,
        "brands": [
            {"catalogue_id": "cooking-oil-sunpure", "brand": "Sunpure", "tier": "standard", "retail_rate": 178.0, "wholesale_tiers": [(0, 142.0), (50, 132.0), (150, 125.0), (300, 118.0)], "base_w": 0.56, "fest_w": 0.52},
            {"catalogue_id": "cooking-oil-freedom", "brand": "Freedom", "tier": "premium", "retail_rate": 152.0, "wholesale_tiers": [(0, 143.0), (50, 137.0), (150, 132.0), (300, 128.0)], "base_w": 0.44, "fest_w": 0.48},
        ],
    },
    "sona-masoori-rice": {
        "unit": "kg",
        "archetype": "pds_staple",
        "base_per_capita": 5.05,  # 5.05 rice + 3.00 ragi = 8.05 kg/person/mo (HCES KA Item 129)
        "carryover_threshold": 20.0,
        "is_substitutable": True,
        "pool_cadence": "monthly",
        "pool_window_days": 10,
        "pre_order_lead_days": 7,
        "brands": [
            {"catalogue_id": "rice-kaveri", "brand": "Kaveri", "tier": "standard", "retail_rate": 62.0, "wholesale_tiers": [(0, 50.0), (100, 46.0), (500, 42.0)], "base_w": 0.65, "fest_w": 0.45},
            {"catalogue_id": "rice-royal", "brand": "Royal Harvest", "tier": "premium", "retail_rate": 68.0, "wholesale_tiers": [(0, 56.0), (100, 52.0), (500, 48.0)], "base_w": 0.35, "fest_w": 0.55},
        ],
    },
    "ragi": {
        "unit": "kg",
        "archetype": "pds_staple",
        "base_per_capita": 3.00,
        "carryover_threshold": 14.0,
        "is_substitutable": False,
        "pool_cadence": "monthly",
        "pool_window_days": 10,
        "pre_order_lead_days": 5,
        "brands": [
            {"catalogue_id": "ragi-kolar", "brand": "Kolar Local", "tier": "standard", "retail_rate": 52.0, "wholesale_tiers": [(0, 46.0), (100, 42.0), (300, 39.0)], "base_w": 1.0, "fest_w": 1.0},
        ],
    },
    "toor-dal": {
        "unit": "kg",
        "archetype": "kitchen_essential",
        "base_per_capita": 0.85,
        "carryover_threshold": 999.0,
        "is_substitutable": True,
        "pool_cadence": "monthly",
        "pool_window_days": 10,
        "pre_order_lead_days": 5,
        "brands": [
            {"catalogue_id": "toor-dal-farm", "brand": "Farm Fresh", "tier": "standard", "retail_rate": 158.0, "wholesale_tiers": [(0, 142.0), (50, 132.0), (150, 122.0)], "base_w": 1.0, "fest_w": 1.0},
        ],
    },
    "sugar": {
        "unit": "kg",
        "archetype": "kitchen_essential",
        "base_per_capita": 0.55,
        "carryover_threshold": 999.0,
        "is_substitutable": True,
        "pool_cadence": "monthly",
        "pool_window_days": 10,
        "pre_order_lead_days": 5,
        "brands": [
            {"catalogue_id": "sugar-madhur", "brand": "Madhur", "tier": "standard", "retail_rate": 46.0, "wholesale_tiers": [(0, 42.0), (100, 40.0), (250, 38.0)], "base_w": 1.0, "fest_w": 1.0},
        ],
    },
    "jaggery": {
        "unit": "kg",
        "archetype": "festive_sweetener",
        "base_per_capita": 0.35,
        "carryover_threshold": 999.0,
        "is_substitutable": True,
        "pool_cadence": "monthly",
        "pool_window_days": 10,
        "pre_order_lead_days": 5,
        "brands": [
            {"catalogue_id": "jaggery-mandya", "brand": "Mandya Organic", "tier": "standard", "retail_rate": 64.0, "wholesale_tiers": [(0, 46.0), (50, 42.0), (150, 38.0)], "base_w": 1.0, "fest_w": 1.0},
        ],
    },
    "iodised-salt": {
        "unit": "kg",
        "archetype": "kitchen_carryover",
        "base_per_capita": 0.22,
        "carryover_threshold": 2.0,
        "is_substitutable": False,
        "pool_cadence": "monthly",
        "pool_window_days": 10,
        "pre_order_lead_days": 5,
        "brands": [
            {"catalogue_id": "salt-tata", "brand": "Tata Salt", "tier": "standard", "retail_rate": 28.0, "wholesale_tiers": [(0, 25.0), (50, 23.0), (150, 21.0)], "base_w": 1.0, "fest_w": 1.0},
        ],
    },
    "bathing-soap": {
        "unit": "pack",
        "archetype": "kitchen_carryover",
        "base_per_capita": 0.35,
        "carryover_threshold": 2.5,
        "is_substitutable": False,
        "pool_cadence": "monthly",
        "pool_window_days": 10,
        "pre_order_lead_days": 5,
        "brands": [
            {"catalogue_id": "soap-mysore", "brand": "Mysore Sandal", "tier": "premium", "retail_rate": 140.0, "wholesale_tiers": [(0, 128.0), (40, 120.0), (100, 114.0)], "base_w": 1.0, "fest_w": 1.0},
        ],
    },
    "milk": {
        "unit": "litre",
        "archetype": "daily_perishable",
        "base_per_capita": 1.20,
        "carryover_threshold": 999.0,
        "is_substitutable": True,
        "pool_cadence": "weekly",
        "pool_window_days": 3,
        "pre_order_lead_days": 1,
        "brands": [
            {"catalogue_id": "milk-nandini", "brand": "Nandini", "tier": "standard", "retail_rate": 54.0, "wholesale_tiers": [(0, 50.0), (100, 48.0), (250, 46.0)], "base_w": 0.78, "fest_w": 0.72},
            {"catalogue_id": "milk-amul", "brand": "Amul", "tier": "premium", "retail_rate": 58.0, "wholesale_tiers": [(0, 54.0), (50, 51.0), (100, 48.0)], "base_w": 0.22, "fest_w": 0.28},
        ],
    },
    "tomatoes": {
        "unit": "kg",
        "archetype": "daily_perishable",
        "base_per_capita": 1.00,
        "carryover_threshold": 999.0,
        "is_substitutable": False,
        "pool_cadence": "weekly",
        "pool_window_days": 3,
        "pre_order_lead_days": 1,
        "brands": [
            {"catalogue_id": "tomatoes-kolar", "brand": "Kolar Farm Fresh", "tier": "standard", "retail_rate": 28.0, "wholesale_tiers": [(0, 18.0), (100, 14.0), (250, 11.0)], "base_w": 1.0, "fest_w": 1.0},
        ],
    },
    "urea-fertiliser": {
        "unit": "bag",
        "archetype": "seasonal_agri",
        "base_per_hh": 1.2,
        "carryover_threshold": 999.0,
        "is_substitutable": False,
        "pool_cadence": "seasonal_advance",
        "pool_window_days": 30,
        "pre_order_lead_days": 21,
        "brands": [
            {"catalogue_id": "urea-iffco", "brand": "IFFCO", "tier": "strict_sku", "retail_rate": 267.0, "wholesale_tiers": [(0, 262.0), (50, 258.0), (150, 254.0)], "base_w": 1.0, "fest_w": 1.0},
        ],
    },
    "dap-fertiliser": {
        "unit": "bag",
        "archetype": "seasonal_agri",
        "base_per_hh": 1.0,
        "carryover_threshold": 999.0,
        "is_substitutable": False,
        "pool_cadence": "seasonal_advance",
        "pool_window_days": 30,
        "pre_order_lead_days": 21,
        "brands": [
            {"catalogue_id": "dap-iffco", "brand": "IFFCO", "tier": "strict_sku", "retail_rate": 1350.0, "wholesale_tiers": [(0, 1330.0), (40, 1315.0), (100, 1300.0)], "base_w": 1.0, "fest_w": 1.0},
        ],
    },
    "cattle-feed": {
        "unit": "bag",
        "archetype": "livestock",
        "base_per_cattle": 0.56,  # 28 kg / 50 kg bag = 0.56 bags/cattle/mo
        "carryover_threshold": 999.0,
        "is_substitutable": False,
        "pool_cadence": "biweekly",
        "pool_window_days": 5,
        "pre_order_lead_days": 3,
        "brands": [
            {"catalogue_id": "cattle-feed-nandini", "brand": "Nandini Gold", "tier": "strict_sku", "retail_rate": 1420.0, "wholesale_tiers": [(0, 1320.0), (30, 1240.0), (80, 1160.0)], "base_w": 1.0, "fest_w": 1.0},
        ],
    },
}


def resolve_wholesale_rate(tiers, pool_qty, price_season_idx=1.0):
    """Resolve bulk wholesale unit price from supplier quantity tiers + mild seasonal index."""
    rate = tiers[0][1]
    for min_q, p in tiers:
        if pool_qty >= min_q:
            rate = p
    return round(rate * price_season_idx, 2)


# ==============================================================================
# 3. GENERATE KOLAR HOUSEHOLDS (HCES Rural Karnataka Calibrated)
# ==============================================================================
def generate_households(villages):
    rows = []
    for v in villages:
        vtype = v["village_type"]
        for i in range(v["n_hh"]):
            hh_id = f"{v['village_id']}_hh_{i:03d}"
            # Exact Kolar District HCES LEVEL-03 (District=27, n=140) HH_Size_FDQ bucket distribution
            family_size = int(np.random.choice([2, 4, 6, 8], p=[0.171, 0.543, 0.257, 0.029]))

            if vtype == "dry_farming":
                livelihood = np.random.choice(["farmer", "dairy", "wage_other"], p=[0.65, 0.15, 0.20])
                land = np.random.choice(["none", "marginal_lt_2ac", "medium_2ac_plus"], p=[0.12, 0.65, 0.23])
                irrigation = np.random.choice(["none", "rainfed", "irrigated"], p=[0.12, 0.70, 0.18])
                crop = "ragi" if land != "none" else "none"
                cattle = int(np.random.choice([0, 1, 2, 4], p=[0.42, 0.32, 0.21, 0.05]))
            elif vtype == "horticulture":
                livelihood = np.random.choice(["farmer", "dairy", "wage_other"], p=[0.62, 0.15, 0.23])
                land = np.random.choice(["none", "marginal_lt_2ac", "medium_2ac_plus"], p=[0.15, 0.58, 0.27])
                irrigation = np.random.choice(["none", "rainfed", "irrigated"], p=[0.15, 0.27, 0.58])
                crop = "tomato" if land != "none" else "none"
                cattle = int(np.random.choice([0, 1, 2, 4], p=[0.48, 0.27, 0.20, 0.05]))
            elif vtype == "dairy":
                livelihood = np.random.choice(["farmer", "dairy", "wage_other"], p=[0.25, 0.55, 0.20])
                land = np.random.choice(["none", "marginal_lt_2ac", "medium_2ac_plus"], p=[0.20, 0.58, 0.22])
                irrigation = np.random.choice(["none", "rainfed", "irrigated"], p=[0.20, 0.48, 0.32])
                crop = "ragi" if land != "none" else "none"
                cattle = int(np.random.choice([0, 2, 4, 6], p=[0.15, 0.35, 0.35, 0.15]))
            else:
                livelihood = np.random.choice(["farmer", "dairy", "wage_other"], p=[0.50, 0.25, 0.25])
                land = np.random.choice(["none", "marginal_lt_2ac", "medium_2ac_plus"], p=[0.15, 0.60, 0.25])
                irrigation = np.random.choice(["none", "rainfed", "irrigated"], p=[0.15, 0.53, 0.32])
                crop = np.random.choice(["ragi", "tomato"], p=[0.6, 0.4]) if land != "none" else "none"
                cattle = int(np.random.choice([0, 1, 2, 4], p=[0.35, 0.30, 0.25, 0.10]))

            has_pds = bool(np.random.choice([True, False], p=[0.91, 0.09]))
            spending_tier = np.random.choice(["budget", "standard", "premium"], p=[0.33, 0.51, 0.16])
            default_flex = bool(
                np.random.choice(
                    [True, False],
                    p=[0.38 if spending_tier == "budget" else 0.22, 0.62 if spending_tier == "budget" else 0.78],
                )
            )
            min_switch_savings = round(float(np.random.uniform(0.05, 0.12)), 2) if default_flex else 1.0
            income_rhythm = "steady" if (livelihood in ["dairy", "wage_other"] or land == "none") else "seasonal_harvest"

            rows.append({
                "household_id": hh_id,
                "village_id": v["village_id"],
                "village_name": v["name"],
                "state": v["state"],
                "district": v["district"],
                "taluk": v["taluk"],
                "village_type": vtype,
                "split": v["split"],
                "family_size_bucket": family_size,
                "primary_livelihood": livelihood,
                "has_pds_ration": has_pds,
                "default_brand_flex": default_flex,
                "min_switch_savings": min_switch_savings,
                "land_bucket": land,
                "primary_crop": crop,
                "irrigation_type": irrigation,
                "cattle_count": cattle,
                "spending_tier": spending_tier,
                "income_rhythm": income_rhythm,
            })
    return pd.DataFrame(rows)


# ==============================================================================
# 4. FULL KARNATAKA FESTIVAL & AGRO CALENDAR (2025-01 TO 2026-12)
# ==============================================================================
def load_kolar_nasa_weather() -> dict[str, tuple[float, float]]:
    """Aggregate real NASA POWER Kolar daily rainfall (PRECTOTCORR) & soil wetness (GWETTOP)."""
    nasa_path = Path("datasets/weather/kolar_nasa_power_daily.csv")
    if not nasa_path.exists():
        return {}
    df = pd.read_csv(nasa_path, skiprows=14)
    df = df[(df["PRECTOTCORR"] >= 0) & (df["GWETTOP"] >= 0)].copy()
    dt = pd.to_datetime(df["YEAR"].astype(str) + df["DOY"].astype(str).str.zfill(3), format="%Y%j")
    df["year_month"] = dt.dt.strftime("%Y-%m")
    agg = df.groupby("year_month").agg(rain=("PRECTOTCORR", "sum"), wet=("GWETTOP", "mean"))
    return {ym: (round(float(r["rain"]), 1), round(float(r["wet"]), 3)) for ym, r in agg.iterrows()}


def build_calendar(n_months=24):
    dates = pd.date_range("2025-01-01", periods=n_months, freq="MS")
    cal = []
    normal_rain = {1: 2.5, 2: 3.5, 3: 11.0, 4: 38.0, 5: 80.0, 6: 62.0, 7: 78.0, 8: 92.0, 9: 138.0, 10: 168.0, 11: 52.0, 12: 22.0}
    nasa_weather = load_kolar_nasa_weather()
    for idx, dt in enumerate(dates):
        y, m = dt.year, dt.month
        ym = dt.strftime("%Y-%m")
        is_sankranti = int(m == 1)
        is_shivaratri = int(m == 2)
        is_ugadi = int(m == 3)
        is_basava_akshaya = int(m == 4 or (y == 2025 and m == 5))
        is_varamahalakshmi = int(m == 8)
        is_gowri_ganesha = int((y == 2025 and m == 8) or (y == 2026 and m == 9))
        is_dasara = int((y == 2025 and m == 9) or (y == 2026 and m == 10))
        is_diwali = int((y == 2025 and m == 10) or (y == 2026 and m == 11))
        is_karthika_rajyotsava = int(m == 11)
        is_vaikunta_spillover = int(m == 12)

        is_kharif_sowing = int(m in [5, 6])
        is_rabi_sowing = int(m in [9, 10])
        if ym in nasa_weather:
            rain_mm, soil_wetness = nasa_weather[ym]
        else:
            rain_mm = round(max(0.0, normal_rain[m] * np.random.normal(1.0, 0.15)), 1)
            soil_wetness = 0.48

        lift = (
            0.35 * is_sankranti
            + 0.10 * is_shivaratri
            + 0.45 * is_ugadi
            + 0.12 * is_basava_akshaya
            + 0.25 * is_varamahalakshmi
            + 0.35 * is_gowri_ganesha
            + 0.30 * is_dasara
            + 0.55 * is_diwali
            + 0.12 * (is_karthika_rajyotsava and not is_diwali)
            + (0.14 if (y == 2026 and m == 12) else 0.08 * is_vaikunta_spillover)
        )
        festival_multiplier = round(min(1.65, 1.0 + lift), 3)
        is_major_festival = int(is_sankranti or is_ugadi or is_gowri_ganesha or is_dasara or is_diwali)

        cal.append({
            "month_idx": idx + 1,
            "year_month": ym,
            "month": m,
            "month_sin": np.sin(2 * np.pi * m / 12),
            "month_cos": np.cos(2 * np.pi * m / 12),
            "is_sankranti": is_sankranti,
            "is_shivaratri": is_shivaratri,
            "is_ugadi": is_ugadi,
            "is_basava_akshaya": is_basava_akshaya,
            "is_varamahalakshmi": is_varamahalakshmi,
            "is_gowri_ganesha": is_gowri_ganesha,
            "is_dasara": is_dasara,
            "is_diwali": is_diwali,
            "is_karthika_rajyotsava": is_karthika_rajyotsava,
            "is_vaikunta_spillover": is_vaikunta_spillover,
            "is_festival": is_major_festival,
            "festival_multiplier": festival_multiplier,
            "is_kharif_sowing": is_kharif_sowing,
            "is_rabi_sowing": is_rabi_sowing,
            "rainfall_mm": rain_mm,
            "soil_wetness": soil_wetness,
        })
    return pd.DataFrame(cal)


def pick_brand_sku(prod_group, tier, is_fest):
    brands_meta = PRODUCTS[prod_group]["brands"]
    if len(brands_meta) == 1:
        return brands_meta[0]
    weights = []
    for b in brands_meta:
        w = b["fest_w"] if is_fest else b["base_w"]
        if tier == "premium" and b["tier"] == "premium":
            w *= 1.6
        elif tier == "budget" and not is_fest and b["tier"] == "standard":
            w *= 1.4
        weights.append(w)
    probs = np.array(weights, dtype=float)
    probs /= probs.sum()
    idx = int(np.random.choice(len(brands_meta), p=probs))
    return brands_meta[idx]


# ==============================================================================
# 5. SIMULATE ORDERS WITH PRICE-ELASTICITY, CARRYOVER & REAL WHOLESALE TIERS
# ==============================================================================
def simulate_orders(hh_df, cal_df):
    raw_orders = []
    prev_qty = {(hh_id, pg): 0.0 for hh_id in hh_df["household_id"] for pg in PRODUCTS}

    for _, c in cal_df.iterrows():
        fest_mult = c["festival_multiplier"]
        is_fest = bool(c["is_festival"])
        m = int(c["month"])

        for _, h in hh_df.iterrows():
            hh_id = h["household_id"]
            fsize = h["family_size_bucket"]
            tier = h["spending_tier"]

            for pg, meta in PRODUCTS.items():
                arch = meta["archetype"]
                qty = 0.0

                if arch in ("kitchen_carryover", "kitchen_essential", "festive_sweetener", "pds_staple"):
                    # Carryover damping if stocked up above threshold last month
                    carry_damp = 0.45 if prev_qty[(hh_id, pg)] >= meta["carryover_threshold"] else 1.0
                    # Price-elasticity: higher potential wholesale discount boosts participation
                    best_disc = (meta["brands"][0]["retail_rate"] - meta["brands"][0]["wholesale_tiers"][-1][1]) / meta["brands"][0]["retail_rate"]
                    elastic_boost = 0.06 if (best_disc >= 0.12 and tier in ("budget", "standard")) else 0.0
                    base_p = 0.72 if arch == "pds_staple" else (0.68 if pg in ("iodised-salt", "bathing-soap") else 0.76)
                    part_p = min(0.96, (base_p + elastic_boost + 0.14 * c["is_festival"]) * carry_damp)

                    if np.random.rand() < part_p:
                        pds_mult = 0.35 if (arch == "pds_staple" and h["has_pds_ration"]) else 1.0
                        if arch == "festive_sweetener":
                            s_mult = 1.0 + 1.10 * (fest_mult - 1.0)
                        elif arch == "pds_staple":
                            s_mult = 1.0 + 0.45 * (fest_mult - 1.0)
                        elif pg in ("iodised-salt", "bathing-soap"):
                            s_mult = 1.0 + 0.15 * (fest_mult - 1.0)
                        else:
                            s_mult = fest_mult
                        qty = max(1.0, round(meta["base_per_capita"] * fsize * pds_mult * s_mult * np.random.normal(1.0, 0.13)))

                elif arch == "daily_perishable":
                    if pg == "milk":
                        home_factor = 0.15 if h["cattle_count"] > 0 else 1.0
                        if np.random.rand() < (0.80 * home_factor + 0.10 * c["is_festival"]):
                            qty = max(1.0, round(meta["base_per_capita"] * fsize * (1.0 + 0.35 * (fest_mult - 1.0)) * np.random.normal(1.0, 0.12)))
                    elif pg == "tomatoes":
                        home_factor = 0.20 if h["primary_crop"] == "tomato" else 1.0
                        if np.random.rand() < (0.78 * home_factor + 0.10 * c["is_festival"]):
                            qty = max(1.0, round(meta["base_per_capita"] * fsize * (1.0 + 0.25 * (fest_mult - 1.0)) * np.random.normal(1.0, 0.15)))

                elif arch == "seasonal_agri":
                    if h["land_bucket"] != "none" and (c["is_kharif_sowing"] or (c["is_rabi_sowing"] and h["irrigation_type"] == "irrigated")):
                        land_mult = 1.8 if h["land_bucket"] == "medium_2ac_plus" else 1.0
                        if np.random.rand() < 0.85:
                            qty = max(1.0, round(meta["base_per_hh"] * land_mult * np.random.normal(1.0, 0.12)))

                elif arch == "livestock":
                    if h["cattle_count"] > 0 and np.random.rand() < 0.85:
                        summer_boost = 1.25 if m in (3, 4, 5) else 1.0
                        qty = max(1.0, round(meta["base_per_cattle"] * h["cattle_count"] * summer_boost * np.random.normal(1.0, 0.10)))

                if qty > 0:
                    prev_qty[(hh_id, pg)] = qty
                    sku = pick_brand_sku(pg, tier, is_fest)
                    # Determine strict_brand using min_switch_savings vs wholesale discount
                    max_disc = (sku["retail_rate"] - sku["wholesale_tiers"][-1][1]) / sku["retail_rate"]
                    can_switch = meta["is_substitutable"] and h["default_brand_flex"] and (max_disc >= h["min_switch_savings"])
                    strict = True if (not can_switch or (is_fest and np.random.rand() < 0.35)) else False
                    raw_orders.append({
                        "year_month": c["year_month"],
                        "month": m,
                        "village_id": h["village_id"],
                        "household_id": hh_id,
                        "product_group": pg,
                        "catalogue_id": sku["catalogue_id"],
                        "brand": sku["brand"],
                        "unit": meta["unit"],
                        "qty": qty,
                        "strict_brand": strict,
                        "retail_rate_inr": sku["retail_rate"],
                    })
                else:
                    prev_qty[(hh_id, pg)] = 0.0

    orders_df = pd.DataFrame(raw_orders)

    # Second pass: resolve actual bulk wholesale rate from village-month-SKU pool total
    pool_totals = orders_df.groupby(["year_month", "village_id", "product_group", "catalogue_id"])["qty"].transform("sum")
    sku_tiers = {b["catalogue_id"]: b["wholesale_tiers"] for meta in PRODUCTS.values() for b in meta["brands"]}

    # Mild seasonal price index (tomatoes firmer in Apr-Jul; jaggery/oil slightly firmer in Oct-Nov)
    wholesale_rates = []
    for cid, pqty, m in zip(orders_df["catalogue_id"], pool_totals, orders_df["month"]):
        p_idx = 1.0
        if cid == "tomatoes-kolar" and m in (4, 5, 6, 7):
            p_idx = 1.18
        elif cid in ("cooking-oil-sunpure", "cooking-oil-freedom", "jaggery-mandya") and m in (10, 11):
            p_idx = 1.03
        wholesale_rates.append(resolve_wholesale_rate(sku_tiers[cid], float(pqty), p_idx))

    orders_df["wholesale_rate_inr"] = wholesale_rates
    orders_df["retail_spend_inr"] = (orders_df["qty"] * orders_df["retail_rate_inr"]).round(2)
    orders_df["wholesale_spend_inr"] = (orders_df["qty"] * orders_df["wholesale_rate_inr"]).round(2)
    orders_df["household_savings_inr"] = (orders_df["retail_spend_inr"] - orders_df["wholesale_spend_inr"]).round(2)
    orders_df = orders_df.drop(columns=["month"])
    return orders_df


# ==============================================================================
# 6. BUILD VILLAGE-MONTH FORECAST TABLE + TIDY N-BRAND TABLE
# ==============================================================================
def build_datasets(hh_df, cal_df, orders_df):
    hh_df = hh_df.copy()
    hh_df["land_weight"] = hh_df["land_bucket"].map({"none": 0.0, "marginal_lt_2ac": 1.0, "medium_2ac_plus": 1.8})
    hh_df["eff_grain_members"] = hh_df["family_size_bucket"] * np.where(hh_df["has_pds_ration"], 0.35, 1.0)

    v_feats = (
        hh_df.groupby(["village_id", "village_name", "state", "district", "taluk", "village_type", "split"])
        .agg(
            verified_households=("household_id", "count"),
            total_family_members=("family_size_bucket", "sum"),
            avg_family_size=("family_size_bucket", "mean"),
            pds_ration_ratio=("has_pds_ration", "mean"),
            irrigated_farm_ratio=("irrigation_type", lambda s: (s == "irrigated").mean()),
            steady_income_ratio=("income_rhythm", lambda s: (s == "steady").mean()),
            total_cattle=("cattle_count", "sum"),
            budget_tier_share=("spending_tier", lambda s: (s == "budget").mean()),
            premium_tier_share=("spending_tier", lambda s: (s == "premium").mean()),
            flex_buyer_share=("default_brand_flex", "mean"),
            farmer_hh_share=("primary_livelihood", lambda s: (s == "farmer").mean()),
            dairy_hh_share=("primary_livelihood", lambda s: (s == "dairy").mean()),
            cattle_per_hh=("cattle_count", "mean"),
            weighted_land_index=("land_weight", "mean"),
            ragi_farmer_share=("primary_crop", lambda s: (s == "ragi").mean()),
            tomato_farmer_share=("primary_crop", lambda s: (s == "tomato").mean()),
            effective_grain_consumers=("eff_grain_members", "sum"),
        )
        .reset_index()
    )

    cat_meta = pd.DataFrame([
        {
            "product_group": pg,
            "unit": meta["unit"],
            "pool_cadence": meta["pool_cadence"],
            "pool_window_days": meta["pool_window_days"],
            "pre_order_lead_days": meta["pre_order_lead_days"],
            "n_brands": len(meta["brands"]),
            "is_substitutable": meta["is_substitutable"],
            "base_retail_rate_inr": float(np.mean([b["retail_rate"] for b in meta["brands"]])),
            "base_wholesale_rate_inr": float(np.mean([b["wholesale_tiers"][0][1] for b in meta["brands"]])),
        }
        for pg, meta in PRODUCTS.items()
    ])
    grid = v_feats.merge(cal_df, how="cross").merge(cat_meta, how="cross")
    grid["irrigated_rabi_exposure"] = grid["irrigated_farm_ratio"] * grid["is_rabi_sowing"]
    grid["summer_cattle_load"] = grid["total_cattle"] * grid["month"].isin([3, 4, 5]).astype(int)

    orders_df = orders_df.copy()
    orders_df["flex_part"] = np.where(~orders_df["strict_brand"], orders_df["qty"], 0.0)
    tot_agg = (
        orders_df.groupby(["village_id", "year_month", "product_group"])
        .agg(
            total_qty=("qty", "sum"),
            participating_hh=("household_id", "nunique"),
            flex_qty=("flex_part", "sum"),
            total_retail_value_inr=("retail_spend_inr", "sum"),
            total_wholesale_value_inr=("wholesale_spend_inr", "sum"),
            total_village_savings_inr=("household_savings_inr", "sum"),
        )
        .reset_index()
    )

    dataset = grid.merge(tot_agg, on=["village_id", "year_month", "product_group"], how="left")
    for col in ("total_qty", "flex_qty", "total_retail_value_inr", "total_wholesale_value_inr", "total_village_savings_inr"):
        dataset[col] = dataset[col].fillna(0.0).round(2)
    dataset["participating_hh"] = dataset["participating_hh"].fillna(0).astype(int)
    dataset["flex_share"] = np.where(dataset["total_qty"] > 0, (dataset["flex_qty"] / dataset["total_qty"]).round(4), dataset["flex_buyer_share"].round(4))
    dataset["avg_retail_rate_inr"] = np.where(dataset["total_qty"] > 0, (dataset["total_retail_value_inr"] / dataset["total_qty"]).round(2), dataset["base_retail_rate_inr"].round(2))
    dataset["avg_wholesale_rate_inr"] = np.where(dataset["total_qty"] > 0, (dataset["total_wholesale_value_inr"] / dataset["total_qty"]).round(2), dataset["base_wholesale_rate_inr"].round(2))
    dataset["wholesale_discount_pct"] = np.where(
        dataset["avg_retail_rate_inr"] > 0,
        ((dataset["avg_retail_rate_inr"] - dataset["avg_wholesale_rate_inr"]) / dataset["avg_retail_rate_inr"] * 100).round(2),
        0.0,
    )

    # Tidy N-brand dataset
    brand_catalog = pd.DataFrame([
        {
            "product_group": pg,
            "catalogue_id": b["catalogue_id"],
            "brand": b["brand"],
            "brand_tier": b["tier"],
            "unit": meta["unit"],
            "retail_rate_inr": b["retail_rate"],
        }
        for pg, meta in PRODUCTS.items()
        for b in meta["brands"]
    ])
    brand_agg = (
        orders_df.groupby(["village_id", "year_month", "product_group", "catalogue_id", "brand"])
        .agg(
            brand_qty=("qty", "sum"),
            brand_flex_qty=("flex_part", "sum"),
            wholesale_rate_inr=("wholesale_rate_inr", "mean"),
            brand_wholesale_value_inr=("wholesale_spend_inr", "sum"),
            brand_savings_inr=("household_savings_inr", "sum"),
        )
        .reset_index()
    )
    brand_long = dataset[
        ["village_id", "village_name", "district", "village_type", "split", "year_month", "month", "is_festival", "festival_multiplier", "product_group", "pool_cadence", "total_qty"]
    ].merge(brand_catalog, on="product_group", how="left")
    brand_long = brand_long.merge(brand_agg, on=["village_id", "year_month", "product_group", "catalogue_id", "brand"], how="left")
    for col in ("brand_qty", "brand_flex_qty", "brand_wholesale_value_inr", "brand_savings_inr"):
        brand_long[col] = brand_long[col].fillna(0.0).round(2)
    brand_long["wholesale_rate_inr"] = brand_long["wholesale_rate_inr"].fillna(brand_long["retail_rate_inr"]).round(2)
    brand_long["brand_share"] = np.where(brand_long["total_qty"] > 0, (brand_long["brand_qty"] / brand_long["total_qty"]).round(4), 0.0)

    return dataset, brand_long


if __name__ == "__main__":
    out_dir = Path("data/generated")
    out_dir.mkdir(parents=True, exist_ok=True)

    hh_df = generate_households(VILLAGES)
    cal_df = build_calendar(n_months=24)
    orders_df = simulate_orders(hh_df, cal_df)
    train_df, brand_long_df = build_datasets(hh_df, cal_df, orders_df)

    hh_df.to_csv(out_dir / "synthetic_households.csv", index=False)
    orders_df.to_csv(out_dir / "synthetic_orders.csv", index=False)
    train_df.to_csv(out_dir / "village_monthly_forecast_dataset.csv", index=False)
    brand_long_df.to_csv(out_dir / "village_month_brand_dataset.csv", index=False)

    print(f"Households: {len(hh_df)} | Orders: {len(orders_df)} | Forecast rows: {len(train_df)} | Brand rows: {len(brand_long_df)}")
    print("\nChinnapura Sample Rates & Savings (2025-10 Diwali):")
    s = train_df[(train_df["village_name"] == "Chinnapura") & (train_df["year_month"] == "2025-10")][
        ["product_group", "unit", "total_qty", "avg_retail_rate_inr", "avg_wholesale_rate_inr", "wholesale_discount_pct", "total_village_savings_inr"]
    ]
    print(s.to_string(index=False))
