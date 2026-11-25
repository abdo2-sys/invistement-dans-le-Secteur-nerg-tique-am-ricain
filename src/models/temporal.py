"""Prévisions one-step : état mis à jour uniquement APRÈS observation du réel."""
import numpy as np

def walk_forward(result, actual, exog=None):
    preds = []
    state = result
    for i, observed in enumerate(actual):
        x = None if exog is None else exog.iloc[[i]]
        forecast = state.get_forecast(steps=1, exog=x)
        preds.append(float(forecast.predicted_mean.iloc[0]))
        # La valeur réelle n'entre dans l'état qu'après la prévision.
        observation = actual.iloc[[i]]
        state = state.append(observation.to_numpy(),
                             exog=None if x is None else x.to_numpy(), refit=False)
    return np.asarray(preds)
