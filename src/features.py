
"""Variables historiques sans usage de données futures."""

import numpy as np
import pandas as pd


def prepare(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Préparer les données financières et définir les périodes temporelles."""

    d = df.sort_values("Date").copy()

    # Identifier l'actif
    d["ticker"] = ticker

    # Calculer les rendements
    d["return_simple"] = d["Adj Close"].pct_change(fill_method=None)

    d["return_log"] = np.log(
        d["Adj Close"] / d["Adj Close"].shift(1)
    )

    # Volatilité historique sur 20 séances, annualisée
    d["volatility_20d"] = (
        d["return_log"]
        .rolling(20, min_periods=20)
        .std()
        * np.sqrt(252)
    )

    # Découpage temporel strict du projet B04
    dates = pd.to_datetime(d["Date"])

    d["split"] = np.select(
        [
            (dates >= "2018-01-01") & (dates <= "2022-12-31"),
            (dates >= "2023-01-01") & (dates <= "2024-12-31"),
            (dates >= "2025-01-01") & (dates <= "2026-10-30"),
        ],
        ["train", "validation", "test"],
        default="outside"
    )

    # Aucun seuil de régime défini ici :
    # les seuils seront calibrés sur TRAIN uniquement.

    return d


def synchronize(
    xle: pd.DataFrame,
    spy: pd.DataFrame
) -> pd.DataFrame:
    """Synchroniser les données XLE et SPY sur les dates communes."""

    a = xle[
        [
            "Date",
            "Adj Close",
            "return_simple",
            "return_log",
            "volatility_20d",
            "split"
        ]
    ].rename(
        columns={
            "Adj Close": "xle_adj_close",
            "return_simple": "xle_return_simple",
            "return_log": "xle_return_log",
            "volatility_20d": "xle_volatility_20d"
        }
    )

    b = spy[
        [
            "Date",
            "Adj Close",
            "return_simple",
            "return_log"
        ]
    ].rename(
        columns={
            "Adj Close": "spy_adj_close",
            "return_simple": "spy_return_simple",
            "return_log": "spy_return_log"
        }
    )

    return (
        a.merge(
            b,
            on="Date",
            how="inner",
            validate="one_to_one"
        )
        .sort_values("Date")
        .reset_index(drop=True)
    )
