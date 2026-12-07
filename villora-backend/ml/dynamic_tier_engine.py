"""Logistics-Cliff-Aware Dynamic Tier Setting Engine for Halli Santhe / VILLORA.

Reads:
  - datasets/agmarknet/mandi_daily_2026.parquet (Agmarknet APMC Modal_Price in INR/Quintal)
  - datasets/consumer_affairs_fca/wfp_food_prices_ind.csv (DoCA/WFP Retail prices in INR/kg)

Models landed unit cost c(q) for q in [1, 500] using:
  1. 30-day rolling Retail-to-Wholesale Spread S = P_retail - P_wholesale
  2. Wholesale Margin Curve (25% -> 55% -> 80% of spread S unlocked)
  3. Master-Carton / Sack Rounding (k_pack = 12L oil carton, 25kg rice sack, 50kg ragi sack)
  4. Karnataka LCV Vehicle Payload Cliffs (Piaggio Ape 500kg/₹800, Tata Ace 750kg/₹1200, Bolero 1500kg/₹2000)
  5. Isotonic Regression (PAVA) + 1D Dynamic Programming to extract optimal K=3 breakpoints (q1, q2, q3).
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

AGMARKNET_PATH = Path("datasets/agmarknet/mandi_daily_2026.parquet")
AGMARKNET_SAMPLE_CSV = Path("datasets/agmarknet/datagovin_karnataka_sample.csv")
WFP_PATH = Path("datasets/consumer_affairs_fca/wfp_food_prices_ind.csv")
OUT_JSON = Path("data/generated/dynamic_price_tiers.json")


def load_latest_agmarknet() -> pd.DataFrame:
    """Combine mandi_daily_2026.parquet with latest datagovin_karnataka_sample.csv (up to Dec 2026)."""
    frames = [pd.read_parquet(AGMARKNET_PATH)]
    if AGMARKNET_SAMPLE_CSV.exists():
        sample = pd.read_csv(AGMARKNET_SAMPLE_CSV).rename(columns={
            "Min_x0020_Price": "Min_Price",
            "Max_x0020_Price": "Max_Price",
            "Modal_x0020_Price": "Modal_Price",
        })
        sample["Arrival_Date"] = pd.to_datetime(sample["Arrival_Date"], dayfirst=True, errors="coerce")
        frames.append(sample)
    df = pd.concat(frames, ignore_index=True)
    df["Arrival_Date"] = pd.to_datetime(df["Arrival_Date"], errors="coerce")
    return df

OIL_DENSITY_KG_PER_L = 0.91
VEHICLES = [
    ("Piaggio Ape (500 kg)", 500.0, 800.0),
    ("Tata Ace (750 kg)", 750.0, 1200.0),
    ("Bolero Pickup (1,500 kg)", 1500.0, 2000.0),
]

COMMODITY_CONFIGS = {
    "sunflower_oil": {
        "display_name": "Sunflower Oil (Packed)",
        "unit": "litre",
        "kg_per_unit": OIL_DENSITY_KG_PER_L,
        "pack_size": 12,  # 12 x 1L master carton
        "repack_penalty_per_unit": 2.50,
        "wfp_commodity": "Oil (sunflower)",
        "agmarknet_commodity": "Sunflower/Sunflower Seed",
        "agmarknet_variety": None,
        "prefer_kolar": False,
        "is_crushed_oil": True,  # Convert seed modal price -> refined packed oil wholesale
    },
    "sona_masoori_rice": {
        "display_name": "Sona Masoori Rice",
        "unit": "kg",
        "kg_per_unit": 1.0,
        "pack_size": 25,  # 25 kg wholesale sack
        "repack_penalty_per_unit": 1.50,
        "wfp_commodity": "Rice",
        "agmarknet_commodity": "Rice",
        "agmarknet_variety": "Sona",
        "prefer_kolar": True,
        "is_crushed_oil": False,
    },
    "ragi": {
        "display_name": "Ragi (Finger Millet)",
        "unit": "kg",
        "kg_per_unit": 1.0,
        "pack_size": 50,  # 50 kg wholesale gunny sack
        "repack_penalty_per_unit": 1.20,
        "wfp_commodity": "Millet (finger)",
        "agmarknet_commodity": "Ragi (Finger Millet)",
        "agmarknet_variety": None,
        "prefer_kolar": True,
        "is_crushed_oil": False,
    },
}


def compute_rolling_spreads(agmarknet_df: pd.DataFrame, wfp_df: pd.DataFrame) -> dict:
    """Normalize units to INR/kg or INR/L and compute 30-day rolling Retail-to-Wholesale Spread."""
    ka_ag = agmarknet_df[agmarknet_df["State"].str.contains("Karnataka", case=False, na=False)].copy()
    ka_ag["Arrival_Date"] = pd.to_datetime(ka_ag["Arrival_Date"])

    ka_wfp = wfp_df[wfp_df["admin1"].str.contains("Karnataka", case=False, na=False)].copy()
    ka_wfp["date"] = pd.to_datetime(ka_wfp["date"])

    results = {}
    for key, cfg in COMMODITY_CONFIGS.items():
        # 1. Retail price (30-day rolling median in Karnataka, normalized to unit)
        w_sub = ka_wfp[ka_wfp["commodity"] == cfg["wfp_commodity"]].sort_values("date")
        max_w_date = w_sub["date"].max()
        w_30d = w_sub[w_sub["date"] >= max_w_date - pd.Timedelta(days=30)]
        if w_30d.empty:
            w_30d = w_sub[w_sub["date"] >= max_w_date - pd.Timedelta(days=60)]
        p_retail_per_kg = float(w_30d["price"].median())
        p_retail = round(p_retail_per_kg * cfg["kg_per_unit"], 2)

        # 2. Wholesale price (Agmarknet INR/Quintal -> INR/kg or INR/L)
        a_sub = ka_ag[ka_ag["Commodity"].str.contains(cfg["agmarknet_commodity"], case=False, na=False, regex=False)]
        if cfg["agmarknet_variety"]:
            v_sub = a_sub[a_sub["Variety"].str.contains(cfg["agmarknet_variety"], case=False, na=False)]
            if not v_sub.empty:
                a_sub = v_sub
        if cfg["prefer_kolar"]:
            k_sub = a_sub[a_sub["District"].str.contains("Kolar", case=False, na=False)]
            if not k_sub.empty:
                a_sub = k_sub

        max_a_date = a_sub["Arrival_Date"].max()
        a_30d = a_sub[a_sub["Arrival_Date"] >= max_a_date - pd.Timedelta(days=30)]
        if a_30d.empty:
            a_30d = a_sub.sort_values("Arrival_Date").tail(10)
        p_mandi_per_kg = float(a_30d["Modal_Price"].median()) / 100.0

        if cfg["is_crushed_oil"]:
            # Sunflower seed (~38% oil yield) -> crude + refining/packaging (~₹18/L) - meal credit
            # Grounds bulk packed sunflower oil wholesale cleanly from seed modal price
            p_wholesale = round((p_mandi_per_kg / 0.38) * 0.72 + 18.0, 2)
        else:
            p_wholesale = round(p_mandi_per_kg * cfg["kg_per_unit"], 2)

        spread = round(max(4.0, p_retail - p_wholesale), 2)
        results[key] = {
            "p_retail": p_retail,
            "p_wholesale": p_wholesale,
            "spread": spread,
            "retail_as_of": str(max_w_date.date()),
            "wholesale_as_of": str(max_a_date.date()),
            "mandi_markets_used": sorted(a_30d["Market"].unique().tolist())[:5],
        }
    return results


def vehicle_trip_cost(weight_kg: float) -> tuple[float, str]:
    """Select cheapest Karnataka LCV combination for weight_kg."""
    for name, cap_kg, trip_cost in VEHICLES:
        if weight_kg <= cap_kg:
            return trip_cost, name
    # Above 1,500 kg: multiple Bolero trips
    n_trips = int(np.ceil(weight_kg / 1500.0))
    return n_trips * 2000.0, f"{n_trips}x Bolero Pickup (1,500 kg)"


def landed_unit_cost_curve(p_retail: float, spread: float, cfg: dict, q_max: int = 500) -> np.ndarray:
    """Compute landed unit cost c(q) for q = 1..q_max with margin, carton, and vehicle cliffs."""
    qs = np.arange(1, q_max + 1, dtype=float)
    costs = np.zeros_like(qs)
    pack = cfg["pack_size"]

    for i, q in enumerate(qs):
        # (a) Wholesale margin curve: unlocks 25% -> 55% -> 80% of spread S smoothly
        if q < 50:
            unlock = 0.25 * (q / 50.0)
        elif q < 200:
            unlock = 0.25 + 0.30 * ((q - 50.0) / 150.0)
        else:
            unlock = 0.55 + 0.25 * min(1.0, (q - 200.0) / 250.0)
        base_wholesale = p_retail - unlock * spread

        # (b) Master-carton / sack rounding penalty when q % pack != 0
        repack = cfg["repack_penalty_per_unit"] if (int(q) % pack != 0) else 0.0

        # (c) Vehicle payload cliff: F_vehicle(q) / q
        trip_cost, _ = vehicle_trip_cost(q * cfg["kg_per_unit"])
        # Small-village pooling amortizes shared truck floor for tiny orders, capped at realistic delivery share
        transport_per_unit = min(spread * 0.35, trip_cost / max(q, 25.0))

        costs[i] = base_wholesale + repack + transport_per_unit

    return np.round(costs, 2)


def extract_optimal_tiers_pava_dp(costs: np.ndarray, pack_size: int, p_retail: float, kg_per_unit: float) -> list[dict]:
    """Fit Isotonic Regression (PAVA) then run 1D DP to extract K=3 optimal breakpoints (q1, q2, q3)."""
    qs = np.arange(1, len(costs) + 1, dtype=float)
    # 1. Isotonic Regression (PAVA): enforce monotonically non-increasing unit price
    iso = IsotonicRegression(increasing=False, out_of_bounds="clip")
    mono_costs = iso.fit_transform(qs, costs)

    # 2. Candidate breakpoints snapped to integer multiples of pack_size (within [20, 460])
    candidates = [q for q in range(pack_size, len(costs) - pack_size + 1, pack_size) if 20 <= q <= 450]
    # Ensure at least 3 candidates exist
    if len(candidates) < 3:
        candidates = [30, 100, 250]

    # Prefix sums for O(1) segment squared-error cost in 1D DP
    pref = np.concatenate([[0.0], np.cumsum(mono_costs)])
    pref2 = np.concatenate([[0.0], np.cumsum(mono_costs ** 2)])

    def seg_sse(l_idx: int, r_idx: int) -> float:
        n = r_idx - l_idx
        if n <= 0:
            return 0.0
        s1 = pref[r_idx] - pref[l_idx]
        s2 = pref2[r_idx] - pref2[l_idx]
        return float(s2 - (s1 * s1) / n)

    # Exact 1D DP over 4 segments (3 breakpoints q1 < q2 < q3)
    best_sse = float("inf")
    best_split = None
    n_total = len(costs)
    for i, q1 in enumerate(candidates):
        for j in range(i + 1, len(candidates)):
            q2 = candidates[j]
            if q2 - q1 < pack_size * 2:
                continue
            for k in range(j + 1, len(candidates)):
                q3 = candidates[k]
                if q3 - q2 < pack_size * 2:
                    continue
                sse = seg_sse(0, q1) + seg_sse(q1, q2) + seg_sse(q2, q3) + seg_sse(q3, n_total)
                if sse < best_sse:
                    best_sse = sse
                    best_split = (q1, q2, q3)

    q1, q2, q3 = best_split
    bounds = [(0, q1 - 1), (q1, q2 - 1), (q2, q3 - 1), (q3, None)]
    tiers = []
    prev_price = p_retail
    for idx, (lo, hi) in enumerate(bounds):
        hi_idx = (hi + 1) if hi is not None else n_total
        # Use snapped wholesale price at tier midpoint/start, strictly decreasing
        seg_price = round(float(np.mean(mono_costs[lo:hi_idx])), 2)
        if idx == 0:
            seg_price = min(round(p_retail - 2.0, 2), seg_price)
        else:
            seg_price = min(round(prev_price - 2.0, 2), seg_price)
        prev_price = seg_price

        qty_for_vehicle = max(lo, 1) * kg_per_unit
        _, veh_name = vehicle_trip_cost(qty_for_vehicle)
        if idx == 0:
            reason = f"Starter pool (< {q1} { 'L' if kg_per_unit < 1 else 'kg' }; partial {pack_size}-unit pack)"
        elif idx == 1:
            reason = f"Carton/sack cliff ({q1 // pack_size}x {pack_size}-unit packs; {veh_name} utilization)"
        elif idx == 2:
            reason = f"Bulk margin + {veh_name} payload sweet-spot ({q2 // pack_size}x {pack_size}-unit packs)"
        else:
            reason = f"Full truckload cliff ({q3 // pack_size}x {pack_size}-unit packs; max wholesale spread)"

        tiers.append({
            "from_qty": int(lo),
            "to_qty": int(hi) if hi is not None else None,
            "unit_price": seg_price,
            "savings_per_unit": round(p_retail - seg_price, 2),
            "trigger_reason": reason,
        })
    return tiers


if __name__ == "__main__":
    ag_df = load_latest_agmarknet()
    wfp_df = pd.read_csv(WFP_PATH, low_memory=False)
    spreads = compute_rolling_spreads(ag_df, wfp_df)

    output = {}
    print("=== 30-Day Rolling Retail-to-Wholesale Spreads (Karnataka / Kolar) ===")
    for key, cfg in COMMODITY_CONFIGS.items():
        sp = spreads[key]
        print(f"  {cfg['display_name']:24s} | Retail=₹{sp['p_retail']:.2f}/{cfg['unit']} | Wholesale=₹{sp['p_wholesale']:.2f}/{cfg['unit']} | Spread S=₹{sp['spread']:.2f} | Markets={sp['mandi_markets_used']}")
        curve = landed_unit_cost_curve(sp["p_retail"], sp["spread"], cfg, q_max=500)
        tiers = extract_optimal_tiers_pava_dp(curve, cfg["pack_size"], sp["p_retail"], cfg["kg_per_unit"])
        output[key] = {
            "display_name": cfg["display_name"],
            "unit": cfg["unit"],
            "pack_size": cfg["pack_size"],
            "retail_price_inr": sp["p_retail"],
            "wholesale_price_inr": sp["p_wholesale"],
            "spread_inr": sp["spread"],
            "retail_as_of": sp["retail_as_of"],
            "wholesale_as_of": sp["wholesale_as_of"],
            "mandi_markets_used": sp["mandi_markets_used"],
            "price_tiers": tiers,
        }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nSaved dynamic price tiers to {OUT_JSON}")
    print(json.dumps(output, indent=2))
