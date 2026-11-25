
import numpy as np

def predict_zero(n):
    """Référence : prévoir un rendement nul."""
    return np.zeros(n, dtype=float)


def predict_last_return(history, future):
    """Prévoir le rendement précédent, sans fuite temporelle."""
    previous = float(history.iloc[-1])
    predictions = []

    for observed in future:
        predictions.append(previous)
        previous = float(observed)

    return np.asarray(predictions, dtype=float)
