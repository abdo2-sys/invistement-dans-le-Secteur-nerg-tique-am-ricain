
"""D05 - Construction des variables explicatives."""

import numpy as np
import pandas as pd


FEATURES = [
    "xle_lag_1",
    "xle_lag_2",
    "xle_lag_5",
    "spy_lag_1",
    "spy_lag_5",
    "xle_mean_5",
    "xle_mean_20",
    "xle_vol_5",
    "xle_vol_20",
    "spy_vol_20"
]

TARGET = "target"


def build_features(data):

    df = data.copy()

    required = [
        "Date",
        "split",
        "xle_return_log",
        "spy_return_log"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Colonnes manquantes : {missing}"
        )

    df["Date"] = pd.to_datetime(df["Date"])

    df = df.sort_values("Date").reset_index(drop=True)

    if df["Date"].isna().any():
        raise ValueError("Dates manquantes.")

    if df["Date"].duplicated().any():
        raise ValueError("Dates dupliquees.")

    # =====================================
    # 1. RENDEMENTS RETARDES XLE
    # =====================================

    for lag in [1, 2, 5]:

        df[f"xle_lag_{lag}"] = (
            df["xle_return_log"].shift(lag)
        )

    # =====================================
    # 2. RENDEMENTS RETARDES SPY
    # =====================================

    for lag in [1, 5]:

        df[f"spy_lag_{lag}"] = (
            df["spy_return_log"].shift(lag)
        )

    # =====================================
    # 3. MOYENNES MOBILES XLE
    # =====================================

    for window in [5, 20]:

        df[f"xle_mean_{window}"] = (
            df["xle_return_log"]
            .shift(1)
            .rolling(window)
            .mean()
        )

    # =====================================
    # 4. VOLATILITES HISTORIQUES XLE
    # =====================================

    for window in [5, 20]:

        df[f"xle_vol_{window}"] = (
            df["xle_return_log"]
            .shift(1)
            .rolling(window)
            .std()
        )

    # =====================================
    # 5. VOLATILITE HISTORIQUE SPY
    # =====================================

    df["spy_vol_20"] = (
        df["spy_return_log"]
        .shift(1)
        .rolling(20)
        .std()
    )

    # =====================================
    # 6. VARIABLE CIBLE
    # =====================================

    df[TARGET] = df["xle_return_log"]

    # =====================================
    # 7. NETTOYAGE
    # =====================================

    columns = [
        "Date",
        "split",
        *FEATURES,
        TARGET
    ]

    df = df[columns].copy()

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = df.dropna(
        subset=FEATURES + [TARGET]
    )

    df = df[
        df["split"].isin(
            ["train", "validation", "test"]
        )
    ]

    return df.reset_index(drop=True)


def split_features(df):

    periods = {
        "train": ("2018-01-01", "2022-12-31"),
        "validation": ("2023-01-01", "2024-12-31"),
        "test": ("2025-01-01", "2026-10-30")
    }

    datasets = {}

    for period, (start, end) in periods.items():

        subset = df[
            df["split"] == period
        ].copy()

        if subset.empty:
            raise ValueError(
                f"Periode vide : {period}"
            )

        if not subset["Date"].between(
            start, end
        ).all():
            raise ValueError(
                f"Dates non conformes : {period}"
            )

        datasets[period] = {
            "X": subset[FEATURES],
            "y": subset[TARGET],
            "dates": subset["Date"]
        }

    return datasets
