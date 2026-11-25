from statsmodels.tsa.statespace.sarimax import SARIMAX

def fit_sarimax(y, exog, order=(1, 0, 1)):
    return SARIMAX(y, exog=exog, order=order, seasonal_order=(0, 0, 0, 0),
                   trend='c', enforce_stationarity=False,
                   enforce_invertibility=False).fit(disp=False)
