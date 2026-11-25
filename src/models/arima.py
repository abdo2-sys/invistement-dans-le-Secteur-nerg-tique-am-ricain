from statsmodels.tsa.arima.model import ARIMA

def fit_arima(y, order=(1, 0, 1)):
    return ARIMA(y, order=order, trend='c' if order[1] == 0 else 'n').fit()
