
"""Evaluation commune des modeles D05."""

import time
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)


def compute_metrics(y_true, y_pred):

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if y_true.shape != y_pred.shape:
        raise ValueError("Dimensions incompatibles.")

    if len(y_true) == 0:
        raise ValueError("Echantillon vide.")

    if not np.isfinite(y_true).all():
        raise ValueError("Observations invalides.")

    if not np.isfinite(y_pred).all():
        raise ValueError("Predictions invalides.")

    mae = mean_absolute_error(
        y_true, y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    return {
        "MAE": float(mae),
        "RMSE": float(rmse)
    }


def train_and_evaluate(
    model,
    X_train,
    y_train,
    X_eval,
    y_eval
):

    # Temps d'entrainement.
    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = (
        time.perf_counter() - start
    )

    # Temps de prediction.
    start = time.perf_counter()

    predictions = model.predict(X_eval)

    prediction_time = (
        time.perf_counter() - start
    )

    metrics = compute_metrics(
        y_eval, predictions
    )

    metrics["training_time_s"] = training_time
    metrics["prediction_time_s"] = prediction_time

    return model, predictions, metrics
