
"""Calcul de la VaR et de l'Expected Shortfall."""

import numpy as np
from scipy.stats import norm


def compute_var_es(forecasts):

    df = forecasts.copy()

    # Volatilité journalière en unité décimale.
    sigma = df["volatility_forecast"]

    if not np.isfinite(sigma).all() or (sigma <= 0).any():
        raise ValueError("Volatilités invalides.")

    # Moyenne conditionnelle nulle.
    mu = 0.0

    # Perte logarithmique réellement observée.
    df["loss_real"] = -df["return_real"]

    for confidence in [0.95, 0.99]:

        level = int(confidence * 100)

        # Probabilité de dépassement.
        alpha = 1 - confidence

        # Quantile de la loi normale.
        z = norm.ppf(alpha)

        # Value at Risk.
        df[f"VaR_{level}"] = (
            -mu - sigma * z
        )

        # Expected Shortfall.
        df[f"ES_{level}"] = (
            -mu + sigma * norm.pdf(z) / alpha
        )

        # Dépassement de la VaR.
        df[f"violation_{level}"] = (
            df["loss_real"] > df[f"VaR_{level}"]
        ).astype(int)

    return df
