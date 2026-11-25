import numpy as np

def metrics(actual, predicted):
    y = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if len(y) != len(p) or len(y) == 0 or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('Prévisions/réels invalides')
    err = y - p
    return {'MAE': float(np.mean(np.abs(err))), 'RMSE': float(np.sqrt(np.mean(err ** 2)))}
