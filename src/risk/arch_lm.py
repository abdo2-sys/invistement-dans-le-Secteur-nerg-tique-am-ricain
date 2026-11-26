
"""Test ARCH-LM pour détecter les effets ARCH."""

import numpy as np
from statsmodels.stats.diagnostic import het_arch


def test_arch_lm(residuals, lags=10):

    residuals = np.asarray(residuals, dtype=float)
    residuals = residuals[np.isfinite(residuals)]

    lm_stat, lm_pvalue, f_stat, f_pvalue = het_arch(
        residuals,
        nlags=lags
    )

    return {
        "lags": lags,
        "lm_statistic": float(lm_stat),
        "lm_pvalue": float(lm_pvalue),
        "f_statistic": float(f_stat),
        "f_pvalue": float(f_pvalue),
        "arch_effect": bool(lm_pvalue < 0.05)
    }
