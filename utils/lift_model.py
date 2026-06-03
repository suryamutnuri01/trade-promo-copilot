"""Train and serve the promotion lift + cannibalization models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "promo_type_id",
    "promo_depth_pct",
    "account_size_index",
    "pack_size_ml",
    "is_multipack",
    "week_of_year",
    "duration_weeks",
    "log_baseline_units",
]


def _build_features(promos: pd.DataFrame, accounts_df) -> pd.DataFrame:
    from utils.data_generator import ACCOUNTS, PRODUCTS
    acc = ACCOUNTS.set_index("account_id")
    sku = PRODUCTS.set_index("sku_id")

    df = promos.copy()
    df["account_size_index"] = df["account_id"].map(acc["size_index"])
    df["pack_size_ml"] = df["sku_id"].map(sku["pack_size_ml"])
    df["is_multipack"] = (df["sku_id"].map(sku["pack_type"]) == "multipack").astype(int)
    df["log_baseline_units"] = np.log1p(df["baseline_units_pw"])
    return df[FEATURE_COLS]


def train_models(promos: pd.DataFrame):
    """Return (lift_model, cann_model) trained on historical promotions."""
    X = _build_features(promos, None)
    y_lift = promos["lift_pct_actual"]
    y_cann = promos["cann_pct"]

    def _model():
        return Pipeline([
            ("scaler", StandardScaler()),
            ("gbr", GradientBoostingRegressor(
                n_estimators=200, max_depth=4, learning_rate=0.08,
                subsample=0.85, random_state=42,
            )),
        ])

    lift_model = _model()
    lift_model.fit(X, y_lift)

    cann_model = _model()
    cann_model.fit(X, y_cann)

    return lift_model, cann_model


def predict_scenario(
    lift_model,
    cann_model,
    promo_type_id: int,
    promo_depth_pct: float,
    account_size_index: float,
    pack_size_ml: int,
    is_multipack: bool,
    week_of_year: int,
    duration_weeks: int,
    baseline_units_pw: int,
) -> tuple[float, float]:
    """Return (lift_pct, cann_pct) as decimals, e.g. 0.31 and 0.12."""
    X = pd.DataFrame([{
        "promo_type_id": promo_type_id,
        "promo_depth_pct": promo_depth_pct,
        "account_size_index": account_size_index,
        "pack_size_ml": pack_size_ml,
        "is_multipack": int(is_multipack),
        "week_of_year": week_of_year,
        "duration_weeks": duration_weeks,
        "log_baseline_units": np.log1p(baseline_units_pw),
    }])
    lift = float(np.clip(lift_model.predict(X)[0], 2.0, 90.0))
    cann = float(np.clip(cann_model.predict(X)[0], 0.0, 50.0))
    return lift, cann
