import numpy as np
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller

def diagnostic_series(y):
    v = np.asarray(y, dtype=float)
    if len(v) < 30:
        raise ValueError('Série trop courte')
    return {'adf_pvalue': float(adfuller(v, autolag='AIC')[1])}

def diagnostic_residuals(residuals):
    v = np.asarray(residuals, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 20:
        return {'ljung_box_pvalue_lag10': None}
    return {'ljung_box_pvalue_lag10':
            float(acorr_ljungbox(v, lags=[10], return_df=True)['lb_pvalue'].iloc[0])}
