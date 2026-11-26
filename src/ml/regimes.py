
"""D05 - Analyse des regimes de volatilite."""

import numpy as np
import pandas as pd

from src.ml.evaluation import compute_metrics


def calibrate_regimes(features):

    train = features[
        features["split"] == "train"
    ]

    volatility = train["xle_vol_20"]

    q33 = float(volatility.quantile(0.33))
    q67 = float(volatility.quantile(0.67))

    # Variation relative de la volatilite.
    changes = (
        volatility.pct_change(fill_method=None)
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    shock_threshold = float(
        changes.quantile(0.90)
    )

    return {
        "q33": q33,
        "q67": q67,
        "shock_threshold": shock_threshold,
        "calibration_period": "train"
    }


def assign_regimes(features, thresholds):

    df = features.copy()

    df = df.sort_values("Date")

    volatility = df["xle_vol_20"]

    df["regime"] = np.select(
        [
            volatility <= thresholds["q33"],
            volatility <= thresholds["q67"]
        ],
        [
            "Faible",
            "Modere"
        ],
        default="Fort"
    )

    df["volatility_change"] = (
        volatility.pct_change(fill_method=None)
        .replace([np.inf, -np.inf], np.nan)
    )

    previous_regime = df["regime"].shift(1)

    df["regime_transition"] = (
        previous_regime.notna()
        & (df["regime"] != previous_regime)
    )

    df["shock"] = (
        (df["regime"] == "Fort")
        & (previous_regime != "Fort")
        & (
            df["volatility_change"]
            > thresholds["shock_threshold"]
        )
    )

    return df


def evaluate_regimes(predictions):

    rows = []

    for (period, model, regime), subset in (
        predictions.groupby(
            ["split", "model", "regime"]
        )
    ):

        metrics = compute_metrics(
            subset["actual"],
            subset["prediction"]
        )

        rows.append({
            "split": period,
            "model": model,
            "regime": regime,
            "observations": len(subset),
            **metrics
        })

    return pd.DataFrame(rows)


def evaluate_shocks(predictions):

    rows = []

    for (period, model, shock), subset in (
        predictions.groupby(
            ["split", "model", "shock"]
        )
    ):

        metrics = compute_metrics(
            subset["actual"],
            subset["prediction"]
        )

        rows.append({
            "split": period,
            "model": model,
            "shock": bool(shock),
            "observations": len(subset),
            **metrics
        })

    return pd.DataFrame(rows)


def compute_degradation(regime_metrics):

    table = regime_metrics.pivot(
        index=["split", "model"],
        columns="regime",
        values="RMSE"
    ).reset_index()

    if "Faible" not in table.columns:
        table["Faible"] = np.nan

    if "Fort" not in table.columns:
        table["Fort"] = np.nan

    denominator = table["Faible"].replace(
        0, np.nan
    )

    table["degradation_pct"] = (
        100
        * (table["Fort"] - table["Faible"])
        / denominator
    )

    return table
