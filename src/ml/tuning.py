

"""D05 - Recherche des hyperparametres."""

import json
import time
import warnings
import pandas as pd

from sklearn.model_selection import ParameterGrid
from sklearn.exceptions import ConvergenceWarning

from src.ml.ridge import build_ridge
from src.ml.decision_tree import build_decision_tree
from src.ml.boosting import build_boosting
from src.ml.mlp import build_mlp

from src.ml.evaluation import train_and_evaluate


MODEL_BUILDERS = {
    "Ridge": build_ridge,
    "Decision_Tree": build_decision_tree,
    "Gradient_Boosting": build_boosting,
    "MLP": build_mlp
}


PARAM_GRIDS = {

    "Ridge": {
        "alpha": [
            0.01, 0.1, 1.0, 10.0, 100.0
        ]
    },

    "Decision_Tree": {
        "max_depth": [2, 3, 5],
        "min_samples_leaf": [10, 30]
    },

    "Gradient_Boosting": {
        "n_estimators": [50, 100],
        "learning_rate": [0.01, 0.1],
        "max_depth": [2, 3]
    },

    "MLP": {
        "hidden_layer_sizes": [
            (16,),
            (32, 16)
        ],
        "alpha": [0.001, 0.01],
        "learning_rate_init": [0.001, 0.01]
    }
}


def tune_model(
    model_name,
    X_train,
    y_train,
    X_val,
    y_val
):

    builder = MODEL_BUILDERS[model_name]

    configurations = list(
        ParameterGrid(PARAM_GRIDS[model_name])
    )

    rows = []

    best_model = None
    best_predictions = None
    best_params = None
    best_score = (float("inf"), float("inf"))

    search_start = time.perf_counter()

    for index, params in enumerate(
        configurations,
        start=1
    ):

        print(
            f"\n{model_name} : "
            f"{index}/{len(configurations)}"
        )

        print("Hyperparametres :", params)

        model = builder(**params)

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
                    X_train,
                    y_train,
                    X_val,
                    y_val
                )
            )

        convergence_warning = any(
            issubclass(
                warning.category,
                ConvergenceWarning
            )
            for warning in caught
        )

        row = {
            "model": model_name,
            "configuration": index,
            "hyperparameters": json.dumps(params),
            **metrics,
            "convergence_warning": convergence_warning,
            "selection_period": "validation"
        }

        rows.append(row)

        print("MAE :", metrics["MAE"])
        print("RMSE :", metrics["RMSE"])

        print(
            "Training time :",
            metrics["training_time_s"]
        )

        print(
            "Convergence warning :",
            convergence_warning
        )

        score = (
            metrics["RMSE"],
            metrics["MAE"]
        )

        if score < best_score:

            best_score = score
            best_model = model
            best_predictions = predictions
            best_params = params.copy()

    search_time = (
        time.perf_counter() - search_start
    )

    results = pd.DataFrame(rows)

    results = results.sort_values(
        ["RMSE", "MAE"]
    ).reset_index(drop=True)

    results["rank"] = range(
        1, len(results) + 1
    )

    best_result = results.iloc[0].to_dict()

    best_result["search_time_s"] = search_time

    return {
        "model": best_model,
        "predictions": best_predictions,
        "params": best_params,
        "metrics": best_result,
        "all_results": results
    }


def tune_all_models(
    X_train,
    y_train,
    X_val,
    y_val
):

    results = {}

    for model_name in MODEL_BUILDERS:

        print(
            f"\n===== TUNING {model_name} ====="
        )

        results[model_name] = tune_model(
            model_name,
            X_train,
            y_train,
            X_val,
            y_val
        )

    return results
