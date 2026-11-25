from statsmodels.tsa.statespace.sarimax import SARIMAX

def fit_sarima(y, order=(1, 0, 1), seasonal_order=(1, 0, 0, 5)):
    return SARIMAX(y, order=order, seasonal_order=seasonal_order,
                   trend='c', enforce_stationarity=False,
                   enforce_invertibility=False).fit(disp=False)
 