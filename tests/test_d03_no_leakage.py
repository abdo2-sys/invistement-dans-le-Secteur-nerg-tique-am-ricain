import numpy as np
import pandas as pd
from src.models.temporal import walk_forward
from src.models.evaluation import metrics
from src.models.naive import predict_zero
from scripts.run_d03 import load_data

def test_naive():
    assert predict_zero(4).tolist() == [0., 0., 0., 0.]

def test_metrics():
    assert metrics([1, 2], [1, 2])['RMSE'] == 0

def test_walk_forward_no_future_leakage():
    from src.models.arima import fit_arima
    y = pd.Series(np.sin(np.arange(80) / 8) / 100)
    fitted = fit_arima(y.iloc[:50], order=(1, 0, 0))
    future1 = y.iloc[50:55].reset_index(drop=True)
    future2 = future1.copy()
    future2.iloc[-1] = 1000  # modification d'un rendement futur
    p1 = walk_forward(fitted, future1)
    p2 = walk_forward(fitted, future2)
    assert np.allclose(p1, p2)

def test_load_data_spy_lag(tmp_path):
    dates = pd.bdate_range('2022-12-29', periods=8)
    df = pd.DataFrame({'Date': dates, 'xle_return_log': np.arange(8)/100,
                       'spy_return_log': np.arange(8)/200,
                       'split': ['train']*2 + ['validation']*3 + ['test']*3})
    p = tmp_path / 'd.csv'
    df.to_csv(p, index=False)
    loaded = load_data(p)
    assert loaded['spy_lag1'].iloc[0] == df['spy_return_log'].iloc[0]
    assert loaded['spy_lag1'].iloc[-1] == df['spy_return_log'].iloc[-2]
