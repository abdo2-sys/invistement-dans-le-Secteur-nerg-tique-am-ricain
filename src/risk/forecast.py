
"""Prévision de volatilité GARCH sans fuite temporelle."""

import numpy as np
import pandas as pd


def forecast_volatility(fitted, future):

    omega = float(fitted.params["omega"])
    alpha = float(fitted.params["alpha[1]"])
    beta = float(fitted.params["beta[1]"])

    variance = float(
        fitted.forecast(
            horizon=1,
            reindex=False
        ).variance.iloc[-1, 0]
    )

    results = []

    for _, row in future.iterrows():

        # Prévision avant observation.
        variance_decimal = variance / 10000
        volatility = np.sqrt(variance_decimal)

        # Rendement réellement observé.
        observed = float(row["xle_return_log"])

        results.append({
            "Date": row["Date"],
            "split": row["split"],
            "return_real": observed,
            "variance_forecast": variance_decimal,
            "volatility_forecast": volatility,
            "volatility_annualized": (
                volatility * np.sqrt(252)
            ),
            "realized_variance_proxy": observed ** 2,
            "realized_volatility_proxy": abs(observed)
        })

        # Mise à jour après observation.
        observed_pct = observed * 100

        variance = (
            omega
            + alpha * observed_pct ** 2
            + beta * variance
        )

    return pd.DataFrame(results)
