"""Synthetic CPG trade promotion dataset for the pitch demo."""

from __future__ import annotations

import numpy as np
import pandas as pd
from datetime import date, timedelta

from utils.economics import calculate_promo_economics

_RNG = np.random.default_rng(42)

# ---------------------------------------------------------------------------
# Master data
# ---------------------------------------------------------------------------

PRODUCTS = pd.DataFrame([
    {"sku_id": "SKU001", "name": "Core Cola 500ml", "short": "CC 500ml", "pack_type": "single", "pack_size_ml": 500, "category": "Cola", "rrp": 0.85, "cost": 0.28, "companion_sku": "SKU003"},
    {"sku_id": "SKU002", "name": "Core Cola 330ml", "short": "CC 330ml", "pack_type": "single", "pack_size_ml": 330, "category": "Cola", "rrp": 0.75, "cost": 0.24, "companion_sku": "SKU004"},
    {"sku_id": "SKU003", "name": "Core Cola 500ml x4", "short": "CC 4-pk", "pack_type": "multipack", "pack_size_ml": 500, "category": "Cola", "rrp": 3.00, "cost": 1.00, "companion_sku": "SKU001"},
    {"sku_id": "SKU004", "name": "Core Cola 330ml x6", "short": "CC 6-pk", "pack_type": "multipack", "pack_size_ml": 330, "category": "Cola", "rrp": 3.50, "cost": 1.20, "companion_sku": "SKU002"},
    {"sku_id": "SKU005", "name": "Diet Cola 500ml", "short": "DC 500ml", "pack_type": "single", "pack_size_ml": 500, "category": "Cola", "rrp": 0.85, "cost": 0.27, "companion_sku": "SKU003"},
    {"sku_id": "SKU006", "name": "Diet Cola 330ml", "short": "DC 330ml", "pack_type": "single", "pack_size_ml": 330, "category": "Cola", "rrp": 0.75, "cost": 0.23, "companion_sku": "SKU004"},
    {"sku_id": "SKU007", "name": "Energy+ 500ml", "short": "E+ 500ml", "pack_type": "single", "pack_size_ml": 500, "category": "Energy", "rrp": 1.49, "cost": 0.55, "companion_sku": None},
    {"sku_id": "SKU008", "name": "Energy+ 250ml", "short": "E+ 250ml", "pack_type": "single", "pack_size_ml": 250, "category": "Energy", "rrp": 1.09, "cost": 0.38, "companion_sku": None},
    {"sku_id": "SKU009", "name": "Fruit Burst 500ml", "short": "FB 500ml", "pack_type": "single", "pack_size_ml": 500, "category": "Juice", "rrp": 0.95, "cost": 0.32, "companion_sku": "SKU010"},
    {"sku_id": "SKU010", "name": "Fruit Burst 4-pack", "short": "FB 4-pk", "pack_type": "multipack", "pack_size_ml": 330, "category": "Juice", "rrp": 2.80, "cost": 1.12, "companion_sku": "SKU009"},
])

ACCOUNTS = pd.DataFrame([
    {"account_id": "ACC001", "name": "Tesco", "channel": "Grocery Multiples", "market_share": 0.27, "size_index": 1.00, "annual_trade_spend": 12_000_000},
    {"account_id": "ACC002", "name": "Sainsbury's", "channel": "Grocery Multiples", "market_share": 0.15, "size_index": 0.74, "annual_trade_spend": 7_000_000},
    {"account_id": "ACC003", "name": "Asda", "channel": "Grocery Multiples", "market_share": 0.14, "size_index": 0.70, "annual_trade_spend": 6_500_000},
    {"account_id": "ACC004", "name": "Morrisons", "channel": "Grocery Multiples", "market_share": 0.10, "size_index": 0.58, "annual_trade_spend": 4_500_000},
    {"account_id": "ACC005", "name": "Ocado", "channel": "Online Pure-Play", "market_share": 0.04, "size_index": 0.32, "annual_trade_spend": 2_000_000},
    {"account_id": "ACC006", "name": "Co-op", "channel": "Convenience", "market_share": 0.06, "size_index": 0.40, "annual_trade_spend": 2_800_000},
    {"account_id": "ACC007", "name": "Aldi", "channel": "Discounters", "market_share": 0.08, "size_index": 0.48, "annual_trade_spend": 3_500_000},
    {"account_id": "ACC008", "name": "Lidl", "channel": "Discounters", "market_share": 0.07, "size_index": 0.44, "annual_trade_spend": 3_000_000},
])

PROMO_TYPES = pd.DataFrame([
    {"type_id": 0, "name": "BOGOF", "base_lift": 0.48, "avg_depth_pct": 50.0, "cann_factor": 0.18, "typical_funding_pct": 0.22},
    {"type_id": 1, "name": "2-for-£3", "base_lift": 0.34, "avg_depth_pct": 15.0, "cann_factor": 0.13, "typical_funding_pct": 0.16},
    {"type_id": 2, "name": "TPR", "base_lift": 0.22, "avg_depth_pct": 20.0, "cann_factor": 0.08, "typical_funding_pct": 0.14},
    {"type_id": 3, "name": "Feature+Display", "base_lift": 0.27, "avg_depth_pct": 0.0, "cann_factor": 0.10, "typical_funding_pct": 0.08},
    {"type_id": 4, "name": "PMP", "base_lift": 0.18, "avg_depth_pct": 25.0, "cann_factor": 0.06, "typical_funding_pct": 0.12},
    {"type_id": 5, "name": "EDLP", "base_lift": 0.12, "avg_depth_pct": 15.0, "cann_factor": 0.04, "typical_funding_pct": 0.10},
])

# ---------------------------------------------------------------------------
# Baseline sales by SKU × account (weekly units at RRP)
# ---------------------------------------------------------------------------

def _baseline_units(sku_id: str, account_id: str) -> int:
    """Realistic baseline weekly units for SKU at account."""
    sku = PRODUCTS.set_index("sku_id").loc[sku_id]
    acc = ACCOUNTS.set_index("account_id").loc[account_id]
    base = {
        "SKU001": 15000, "SKU002": 9000, "SKU003": 4500, "SKU004": 3200,
        "SKU005": 8000, "SKU006": 5500, "SKU007": 6000, "SKU008": 4000,
        "SKU009": 5000, "SKU010": 2500,
    }[sku_id]
    return max(50, int(base * acc["size_index"] * _RNG.uniform(0.9, 1.1)))


def get_baseline_units() -> pd.DataFrame:
    rows = []
    for _, sku in PRODUCTS.iterrows():
        for _, acc in ACCOUNTS.iterrows():
            rows.append({
                "sku_id": sku["sku_id"],
                "sku_name": sku["name"],
                "account_id": acc["account_id"],
                "account_name": acc["name"],
                "baseline_units_pw": _baseline_units(sku["sku_id"], acc["account_id"]),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Historical promotions (2 years, ~480 events)
# ---------------------------------------------------------------------------

def _season_modifier(week_of_year: int) -> float:
    if 13 <= week_of_year <= 26:
        return 1.05
    if 27 <= week_of_year <= 39:
        return 1.08
    if week_of_year >= 40 or week_of_year <= 4:
        return 1.15
    return 0.90


def _generate_lift(promo_type_row, account_row, sku_row, week_of_year: int, duration: int) -> float:
    lift = promo_type_row["base_lift"]
    lift *= (0.85 + account_row["size_index"] * 0.30)  # bigger accounts slightly less lift per event
    lift *= _season_modifier(week_of_year)
    if duration == 1:
        lift *= 1.08
    elif duration > 2:
        lift *= 0.93
    if sku_row["pack_type"] == "multipack":
        lift *= 0.85  # multipacks lift less
    lift += _RNG.normal(0, 0.04)
    return float(np.clip(lift, 0.03, 0.90))


def get_historical_promotions() -> pd.DataFrame:
    baselines = get_baseline_units().set_index(["sku_id", "account_id"])
    prod_map = PRODUCTS.set_index("sku_id")
    acc_map = ACCOUNTS.set_index("account_id")
    pt_map = PROMO_TYPES.set_index("type_id")

    rows = []
    event_id = 1
    start_date = date(2024, 1, 1)

    for week_offset in range(104):  # 2 years
        event_date = start_date + timedelta(weeks=week_offset)
        week_of_year = event_date.isocalendar()[1]

        # ~4–6 events per week
        n_events = int(_RNG.integers(3, 7))
        for _ in range(n_events):
            sku_id = _RNG.choice(PRODUCTS["sku_id"].values)
            account_id = _RNG.choice(ACCOUNTS["account_id"].values)
            type_id = int(_RNG.choice([0, 1, 2, 3, 4, 5], p=[0.10, 0.22, 0.20, 0.18, 0.18, 0.12]))
            duration = int(_RNG.choice([1, 2, 3, 4], p=[0.25, 0.45, 0.20, 0.10]))

            sku = prod_map.loc[sku_id]
            acc = acc_map.loc[account_id]
            pt = pt_map.loc[type_id]

            baseline_units = baselines.loc[(sku_id, account_id), "baseline_units_pw"]
            depth = pt["avg_depth_pct"] * _RNG.uniform(0.7, 1.3)
            depth = float(np.clip(depth, 0, 55))
            promo_price = round(sku["rrp"] * (1 - depth / 100), 2) if depth > 0 else sku["rrp"]
            funding_pct = pt["typical_funding_pct"] * _RNG.uniform(0.8, 1.2)

            lift_pct = _generate_lift(pt, acc, sku, week_of_year, duration)
            cann_pct = pt["cann_factor"] * _RNG.uniform(0.5, 1.5)

            # companion cannibalization
            companion_sku_id = sku.get("companion_sku")
            if companion_sku_id and pd.notna(companion_sku_id):
                companion_sku = prod_map.loc[companion_sku_id]
                companion_margin = companion_sku["rrp"] - companion_sku["cost"]
                companion_baseline = int(baselines.loc[(companion_sku_id, account_id), "baseline_units_pw"])
                cann_units_pw = int(companion_baseline * cann_pct)
            else:
                companion_margin = 0.0
                cann_units_pw = 0

            econ = calculate_promo_economics(
                baseline_units_per_week=int(baseline_units),
                baseline_rrp=float(sku["rrp"]),
                baseline_cost=float(sku["cost"]),
                promo_price=promo_price,
                lift_pct=lift_pct,
                trade_funding_pct=float(funding_pct),
                duration_weeks=duration,
                cannibalized_units_per_week=cann_units_pw,
                companion_margin_per_unit=float(companion_margin),
            )

            rows.append({
                "event_id": f"EVT{event_id:04d}",
                "event_date": event_date,
                "week_of_year": week_of_year,
                "year": event_date.year,
                "sku_id": sku_id,
                "sku_name": sku["name"],
                "sku_short": sku["short"],
                "category": sku["category"],
                "pack_type": sku["pack_type"],
                "pack_size_ml": int(sku["pack_size_ml"]),
                "account_id": account_id,
                "account_name": acc["name"],
                "channel": acc["channel"],
                "promo_type": pt["name"],
                "promo_type_id": type_id,
                "promo_price": promo_price,
                "rrp": float(sku["rrp"]),
                "promo_depth_pct": round(depth, 1),
                "trade_funding_pct": round(float(funding_pct) * 100, 1),
                "duration_weeks": duration,
                "baseline_units_pw": int(baseline_units),
                "lift_pct_actual": round(lift_pct * 100, 1),
                "incremental_units": econ["incremental_units"],
                "trade_investment": econ["trade_investment"],
                "total_net_impact": econ["total_net_impact"],
                "roi_pct": econ["roi_pct"],
                "verdict": econ["recommendation"]["verdict"],
                "cann_pct": round(cann_pct * 100, 1),
            })
            event_id += 1

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Dashboard KPIs
# ---------------------------------------------------------------------------

def get_dashboard_kpis(promos: pd.DataFrame) -> dict:
    ytd = promos[promos["year"] == 2025]
    prior = promos[promos["year"] == 2024]

    def _avg_roi(df):
        total_net = df["total_net_impact"].sum()
        total_inv = df["trade_investment"].sum()
        return round((total_net / total_inv) * 100, 1) if total_inv > 0 else 0.0

    def _roi_pos_pct(df):
        return round((df["roi_pct"] > 0).mean() * 100, 1)

    return {
        "total_trade_spend_ytd": ytd["trade_investment"].sum(),
        "total_trade_spend_py": prior["trade_investment"].sum(),
        "roi_positive_pct_ytd": _roi_pos_pct(ytd),
        "roi_positive_pct_py": _roi_pos_pct(prior),
        "avg_roi_ytd": _avg_roi(ytd),
        "avg_roi_py": _avg_roi(prior),
        "events_ytd": len(ytd),
        "events_py": len(prior),
    }
