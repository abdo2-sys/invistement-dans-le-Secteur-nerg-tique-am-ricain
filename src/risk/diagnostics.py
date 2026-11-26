
"""Diagnostics statistiques du modèle GARCH."""

import numpy as np

from scipy.stats import jarque_bera
from statsmodels.stats.diagnostic import acorr_ljungbox

from src.risk.arch_lm import test_arch_lm


def garch_diagnostics(fitted, lags=10):

    z = np.asarray(fitted.std_resid, dtype=float)
    z = z[np.isfinite(z)]

    # ARCH-LM après GARCH.
    arch_result = test_arch_lm(z, lags=lags)

    # Ljung-Box sur les résidus standardisés.
    lb_residuals = acorr_ljungbox(
        z,
        lags=[lags],
        return_df=True
    )

    # Ljung-Box sur les résidus au carré.
    lb_squared = acorr_ljungbox(
        z ** 2,
        lags=[lags],
        return_df=True
    )

    # Test de normalité.
    jb_stat, jb_pvalue = jarque_bera(z)

    return {
        "observations": int(len(z)),
        "lags": lags,

        "standardized_mean": float(np.mean(z)),
        "standardized_variance": float(np.var(z)),

        "arch_lm_statistic": arch_result["lm_statistic"],
        "arch_lm_pvalue": arch_result["lm_pvalue"],
        "remaining_arch_effect": arch_result["arch_effect"],

        "ljung_box_pvalue": float(
            lb_residuals["lb_pvalue"].iloc[0]
        ),

        "ljung_box_squared_pvalue": float(
            lb_squared["lb_pvalue"].iloc[0]
        ),

        "jarque_bera_statistic": float(jb_stat),
        "jarque_bera_pvalue": float(jb_pvalue)
    }
