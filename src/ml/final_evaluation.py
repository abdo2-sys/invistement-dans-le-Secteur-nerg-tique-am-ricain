
"""D05 - Evaluation finale hors echantillon."""

import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.exceptions import ConvergenceWarning

from src.ml.tuning import MODEL_BUILDERS
from src.ml.evaluation import (
    train_and_evaluate,
    compute_metrics
)


def evaluate_final_models(
    datasets,
    best_hyperparameters,
    models_dir
):

    X_refit = pd.concat([
        datasets["train"]["X"],
        datasets["validation"]["X"]
    ], ignore_index=True)

    y_refit = pd.concat([
        datasets["train"]["y"],
        datasets["validation"]["y"]
    ], ignore_index=True)

    X_test = datasets["test"]["X"]
    y_test = datasets["test"]["y"]
    dates_test = datasets["test"]["dates"]

    metrics_rows = []
    prediction_frames = []

    models_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # =====================================
    # MODELES MACHINE LEARNING
    # =====================================

    for model_name, params in (
        best_hyperparameters.items()
    ):

        print(f"\n===== TEST {model_name} =====")

        model = MODEL_BUILDERS[model_name](
            **params
        )

        with warnings.catch_warnings(
            record=True
        ) as caught:

            warnings.simplefilter(
                "always",
                ConvergenceWarning
            )

            model, predictions, metrics = (
                train_and_evaluate(
                    model,
                    X_refit,
                    y_refit,
                    X_test,
                    y_test
                )
            )

        convergence_warning = any(
            issubclass(
                warning.category,
                ConvergenceWarning
            )
            for warning in caught
        )

        metrics_rows.append({
            "split": "test",
            "model": model_name,
            "observations": len(y_test),
            **metrics,
            "convergence_warning": (
                convergence_warning
            )
        })

        prediction_frames.append(
            pd.DataFrame({
                "Date": dates_test.to_numpy(),
                "split": "test",
                "model": model_name,
                "actual": y_test.to_numpy(),
                "prediction": predictions
            })
        )

        joblib.dump(
            model,
            models_dir / (
                f"D05_{model_name}_final.joblib"
            )
        )

        print("MAE :", metrics["MAE"])
        print("RMSE :", metrics["RMSE"])

    # =====================================
    # BASELINES COMMUNES
    # =====================================

    baselines = {
        "Naif_zero": np.zeros(len(y_test)),
        "Naif_dernier": (
            X_test["xle_lag_1"].to_numpy()
        )
    }

    for model_name, predictions in (
        baselines.items()
    ):

        metrics = compute_metrics(
            y_test,
            predictions
        )

        metrics_rows.append({
            "split": "test",
            "model": model_name,
            "observations": len(y_test),
            **metrics
        })

        prediction_frames.append(
            pd.DataFrame({
                "Date": dates_test.to_numpy(),
                "split": "test",
                "model": model_name,
                "actual": y_test.to_numpy(),
                "prediction": predictions
            })
        )

    return (
        pd.DataFrame(metrics_rows),
        pd.concat(
            prediction_frames,
            ignore_index=True
        )
    )
