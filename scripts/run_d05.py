
"""D05 - Machine Learning et Deep Learning.

Lancer : python -m scripts.run_d05
"""
import joblib

from src.ml.tuning import tune_all_models
from src.ml.final_evaluation import (
    evaluate_final_models
)

from src.ml.comparison import (
    load_d03_predictions,
    align_predictions,
    build_global_comparison
)

from src.ml.regimes import (
    calibrate_regimes,
    assign_regimes,
    evaluate_regimes,
    evaluate_shocks,
    compute_degradation
)

from src.ml.plots import (
    plot_global_comparison,
    plot_regime_comparison,
    plot_degradation
)
from src.ml.plots import (
    plot_tuning_results,
    plot_optimization_comparison
)
from src.ml.ridge import build_ridge
from src.ml.decision_tree import build_decision_tree
from src.ml.boosting import build_boosting
from src.ml.mlp import build_mlp
from src.ml.plots import plot_mlp_loss
from src.ml.plots import (
    plot_boosting_learning_curve
)
from src.ml.plots import (
    plot_feature_importance,
    plot_decision_tree
)
from src.ml.evaluation import (
    train_and_evaluate,
    compute_metrics
)

from src.ml.plots import (
    plot_predictions,
    plot_coefficients
)
from pathlib import Path
import json
import pandas as pd

from src.ml.features import (
    build_features,
    split_features,
    FEATURES,
    TARGET
)


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/processed/XLE_SPY_daily.csv"

OUT = ROOT / "reports"


def main():

    print("\n===== D05 : MACHINE LEARNING =====")

    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        DATA,
        parse_dates=["Date"]
    )

    # =====================================
    # ETAPE 1 : FEATURE ENGINEERING
    # =====================================

    print("\n===== FEATURE ENGINEERING =====")

    features = build_features(df)

    datasets = split_features(features)

    print("Observations initiales :", len(df))

    print("Observations exploitables :", len(features))

    print(
        "Observations exclues :",
        len(df) - len(features)
    )

    print("Nombre de variables :", len(FEATURES))

    print("Variable cible :", TARGET)

    print("\nVariables explicatives :")

    for feature in FEATURES:
        print("-", feature)

    print("\n===== DECOUPAGE TEMPOREL =====")

    summary = []

    for period, dataset in datasets.items():

        X = dataset["X"]
        y = dataset["y"]
        dates = dataset["dates"]

        print(f"\n--- {period.upper()} ---")

        print("Dimensions X :", X.shape)
        print("Dimensions y :", y.shape)

        print("Date debut :", dates.min().date())
        print("Date fin :", dates.max().date())

        summary.append({
            "period": period,
            "observations": len(X),
            "features": X.shape[1],
            "start_date": str(dates.min().date()),
            "end_date": str(dates.max().date())
        })

    print("\n===== PREMIERES OBSERVATIONS =====")

    print(features.head().to_string(index=False))

    print("\n===== VALEURS MANQUANTES =====")

    print(features.isna().sum())

    # =====================================
    # SAUVEGARDE
    # =====================================

    features.to_csv(
        OUT / "D05_features.csv",
        index=False
    )

    pd.DataFrame(summary).to_csv(
        OUT / "D05_dataset_summary.csv",
        index=False
    )

    metadata = {
        "target": TARGET,
        "features": FEATURES,
        "feature_count": len(FEATURES),
        "forecast_horizon": "1 trading session",
        "return_unit": "decimal log return",
        "volatility_unit": "daily decimal",
        "information_available_until": "t-1",
        "splits": summary
    }

    (OUT / "D05_features_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8"
    )

    print("\nFichiers sauvegardes :")
    print("reports/D05_features.csv")
    print("reports/D05_dataset_summary.csv")
    print("reports/D05_features_metadata.json")

    print("\n===== D05 : ETAPE 1 TERMINEE =====")
  
    # =====================================
    # ETAPE 2 : RIDGE REGRESSION
    # =====================================

    print("\n===== D05 : RIDGE REGRESSION =====")

    figures = OUT / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    X_train = datasets["train"]["X"]
    y_train = datasets["train"]["y"]

    X_val = datasets["validation"]["X"]
    y_val = datasets["validation"]["y"]

    dates_val = datasets["validation"]["dates"]

    # Hyperparametre initial.
    alpha = 1.0

    ridge = build_ridge(alpha=alpha)

    # Entrainement et evaluation.
    ridge, predictions, metrics = (
        train_and_evaluate(
            ridge,
            X_train,
            y_train,
            X_val,
            y_val
        )
    )

    print("Alpha :", alpha)

    print("\n===== PERFORMANCES RIDGE =====")

    for key, value in metrics.items():
        print(key, ":", value)

    # =====================================
    # BASELINES COMMUNES
    # =====================================

    naive_zero = y_val.to_numpy() * 0

    naive_last = X_val["xle_lag_1"].to_numpy()

    comparison = pd.DataFrame([
        {
            "model": "Naif_zero",
            **compute_metrics(y_val, naive_zero)
        },
        {
            "model": "Naif_dernier",
            **compute_metrics(y_val, naive_last)
        },
        {
            "model": "Ridge",
            **metrics
        }
    ])

    print("\n===== COMPARAISON BASELINES =====")

    print(comparison.to_string(index=False))

    comparison.to_csv(
        OUT / "D05_ridge_metrics.csv",
        index=False
    )

    # =====================================
    # SAUVEGARDE DES PREVISIONS
    # =====================================

    ridge_results = pd.DataFrame({
        "Date": dates_val.to_numpy(),
        "split": "validation",
        "actual": y_val.to_numpy(),
        "prediction": predictions,
        "naive_zero": naive_zero,
        "naive_last": naive_last
    })

    ridge_results.to_csv(
        OUT / "D05_ridge_predictions.csv",
        index=False
    )

    # =====================================
    # COEFFICIENTS RIDGE
    # =====================================

    coefficients = pd.DataFrame({
        "feature": FEATURES,
        "coefficient": (
            ridge.named_steps["ridge"].coef_
        )
    })

    print("\n===== COEFFICIENTS RIDGE =====")

    print(coefficients.to_string(index=False))

    coefficients.to_csv(
        OUT / "D05_ridge_coefficients.csv",
        index=False
    )

    # =====================================
    # GRAPHIQUES
    # =====================================

    plot_predictions(
        ridge_results,
        "Ridge - Validation",
        figures / "D05_ridge_validation.png"
    )

    plot_coefficients(
        coefficients,
        figures / "D05_ridge_coefficients.png"
    )

    # Sauvegarde des hyperparametres.
    ridge_config = {
        "model": "Ridge",
        "alpha": alpha,
        "standardization": True,
        "selection_status": "initial_configuration",
        "evaluation_period": "validation"
    }

    (OUT / "D05_ridge_config.json").write_text(
        json.dumps(ridge_config, indent=2),
        encoding="utf-8"
    )

    print("\n===== D05 : ETAPE 2 TERMINEE =====")

    # =====================================
    # ETAPE 3 : DECISION TREE REGRESSION
    # =====================================

    print("\n===== D05 : DECISION TREE =====")

    max_depth = 3
    min_samples_leaf = 10

    tree = build_decision_tree(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf
    )

    # =====================================
    # ENTRAINEMENT ET EVALUATION
    # =====================================

    tree, tree_predictions, tree_metrics = (
        train_and_evaluate(
            tree,
            X_train,
            y_train,
            X_val,
            y_val
        )
    )

    print("Max depth :", max_depth)

    print(
        "Min samples leaf :",
        min_samples_leaf
    )

    print(
        "Profondeur reelle :",
        tree.get_depth()
    )

    print(
        "Nombre de feuilles :",
        tree.get_n_leaves()
    )

    print("\n===== PERFORMANCES DECISION TREE =====")

    for key, value in tree_metrics.items():
        print(key, ":", value)

    # =====================================
    # COMPARAISON DES MODELES
    # =====================================

    comparison = pd.concat(
        [
            comparison,
            pd.DataFrame([
                {
                    "model": "Decision_Tree",
                    **tree_metrics
                }
            ])
        ],
        ignore_index=True
    )

    print("\n===== COMPARAISON DES MODELES =====")

    print(
        comparison.sort_values("RMSE")
        .to_string(index=False)
    )

    comparison.to_csv(
        OUT / "D05_tree_metrics.csv",
        index=False
    )

    # =====================================
    # SAUVEGARDE DES PREVISIONS
    # =====================================

    tree_results = pd.DataFrame({
        "Date": dates_val.to_numpy(),
        "split": "validation",
        "actual": y_val.to_numpy(),
        "prediction": tree_predictions,
        "naive_zero": naive_zero,
        "naive_last": naive_last
    })

    tree_results.to_csv(
        OUT / "D05_tree_predictions.csv",
        index=False
    )

    # =====================================
    # IMPORTANCE DES VARIABLES
    # =====================================

    tree_importance = pd.DataFrame({
        "feature": FEATURES,
        "importance": tree.feature_importances_
    })

    tree_importance = (
        tree_importance.sort_values(
            "importance",
            ascending=False
        )
    )

    print("\n===== IMPORTANCE DES VARIABLES =====")

    print(
        tree_importance.to_string(index=False)
    )

    tree_importance.to_csv(
        OUT / "D05_tree_importance.csv",
        index=False
    )

    # =====================================
    # GRAPHIQUES
    # =====================================

    plot_predictions(
        tree_results,
        "Decision Tree - Validation",
        figures / "D05_tree_validation.png"
    )

    plot_feature_importance(
        tree_importance,
        "Decision Tree",
        figures / "D05_tree_importance.png"
    )

    plot_decision_tree(
        tree,
        FEATURES,
        figures / "D05_tree_structure.png"
    )

    # =====================================
    # SAUVEGARDE DES HYPERPARAMETRES
    # =====================================

    tree_config = {
        "model": "Decision_Tree",
        "criterion": "squared_error",
        "max_depth": max_depth,
        "min_samples_leaf": min_samples_leaf,
        "random_state": 42,
        "standardization": False,
        "actual_depth": tree.get_depth(),
        "number_of_leaves": tree.get_n_leaves(),
        "selection_status": "initial_configuration",
        "evaluation_period": "validation"
    }

    (OUT / "D05_tree_config.json").write_text(
        json.dumps(tree_config, indent=2),
        encoding="utf-8"
    )

    print("\n===== D05 : ETAPE 3 TERMINEE =====")


    # =====================================
    # ETAPE 4 : GRADIENT BOOSTING
    # =====================================

    print("\n===== D05 : GRADIENT BOOSTING =====")

    n_estimators = 100
    learning_rate = 0.1
    max_depth = 2
    min_samples_leaf = 10

    boosting = build_boosting(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf
    )

    # =====================================
    # ENTRAINEMENT ET EVALUATION
    # =====================================

    boosting, boosting_predictions, boosting_metrics = (
        train_and_evaluate(
            boosting,
            X_train,
            y_train,
            X_val,
            y_val
        )
    )

    print("Nombre d'arbres :", n_estimators)
    print("Learning rate :", learning_rate)
    print("Max depth :", max_depth)

    print("\n===== PERFORMANCES BOOSTING =====")

    for key, value in boosting_metrics.items():
        print(key, ":", value)

    # =====================================
    # COMPARAISON DES MODELES
    # =====================================

    comparison = pd.concat(
        [
            comparison,
            pd.DataFrame([
                {
                    "model": "Gradient_Boosting",
                    **boosting_metrics
                }
            ])
        ],
        ignore_index=True
    )

    print("\n===== COMPARAISON DES MODELES =====")

    print(
        comparison.sort_values("RMSE")
        .to_string(index=False)
    )

    comparison.to_csv(
        OUT / "D05_boosting_metrics.csv",
        index=False
    )

    # =====================================
    # SAUVEGARDE DES PREVISIONS
    # =====================================

    boosting_results = pd.DataFrame({
        "Date": dates_val.to_numpy(),
        "split": "validation",
        "actual": y_val.to_numpy(),
        "prediction": boosting_predictions,
        "naive_zero": naive_zero,
        "naive_last": naive_last
    })

    boosting_results.to_csv(
        OUT / "D05_boosting_predictions.csv",
        index=False
    )

    # =====================================
    # IMPORTANCE DES VARIABLES
    # =====================================

    boosting_importance = pd.DataFrame({
        "feature": FEATURES,
        "importance": boosting.feature_importances_
    })

    boosting_importance = (
        boosting_importance.sort_values(
            "importance",
            ascending=False
        )
    )

    print("\n===== IMPORTANCE DES VARIABLES =====")

    print(
        boosting_importance.to_string(index=False)
    )

    boosting_importance.to_csv(
        OUT / "D05_boosting_importance.csv",
        index=False
    )

    # =====================================
    # COURBE D'APPRENTISSAGE
    # =====================================

    learning_rows = []

    train_stages = boosting.staged_predict(X_train)
    val_stages = boosting.staged_predict(X_val)

    for iteration, (pred_train, pred_val) in enumerate(
        zip(train_stages, val_stages),
        start=1
    ):

        train_stage_metrics = compute_metrics(
            y_train,
            pred_train
        )

        val_stage_metrics = compute_metrics(
            y_val,
            pred_val
        )

        learning_rows.append({
            "iteration": iteration,
            "train_RMSE": train_stage_metrics["RMSE"],
            "validation_RMSE": val_stage_metrics["RMSE"]
        })

    learning_curve = pd.DataFrame(
        learning_rows
    )

    learning_curve.to_csv(
        OUT / "D05_boosting_learning_curve.csv",
        index=False
    )

    print("\n===== COURBE D'APPRENTISSAGE =====")

    print(
        learning_curve.tail().to_string(index=False)
    )

    # =====================================
    # GRAPHIQUES
    # =====================================

    plot_predictions(
        boosting_results,
        "Gradient Boosting - Validation",
        figures / "D05_boosting_validation.png"
    )

    plot_feature_importance(
        boosting_importance,
        "Gradient Boosting",
        figures / "D05_boosting_importance.png"
    )

    plot_boosting_learning_curve(
        learning_curve,
        figures / "D05_boosting_learning_curve.png"
    )

    # =====================================
    # SAUVEGARDE DES HYPERPARAMETRES
    # =====================================

    boosting_config = {
        "model": "Gradient_Boosting",
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "max_depth": max_depth,
        "min_samples_leaf": min_samples_leaf,
        "loss": "squared_error",
        "random_state": 42,
        "standardization": False,
        "selection_status": "initial_configuration",
        "evaluation_period": "validation"
    }

    (OUT / "D05_boosting_config.json").write_text(
        json.dumps(boosting_config, indent=2),
        encoding="utf-8"
    )

    print("\n===== D05 : ETAPE 4 TERMINEE =====")

    # =====================================
    # ETAPE 5 : MULTI-LAYER PERCEPTRON
    # =====================================

    print("\n===== D05 : MLP REGRESSION =====")

    hidden_layers = (32, 16)
    mlp_alpha = 0.001
    mlp_learning_rate = 0.001
    max_iter = 500

    mlp = build_mlp(
        hidden_layer_sizes=hidden_layers,
        alpha=mlp_alpha,
        learning_rate_init=mlp_learning_rate,
        max_iter=max_iter
    )

    # =====================================
    # ENTRAINEMENT ET EVALUATION
    # =====================================

    mlp, mlp_predictions, mlp_metrics = (
        train_and_evaluate(
            mlp,
            X_train,
            y_train,
            X_val,
            y_val
        )
    )

    # Recuperation du reseau entraine.
    network = mlp.regressor_.named_steps["mlp"]

    print("Architecture :", hidden_layers)
    print("Alpha :", mlp_alpha)
    print("Learning rate :", mlp_learning_rate)

    print("Nombre d'epoques :", network.n_iter_)
    print("Loss finale :", network.loss_)

    # Nombre de poids et de biais.
    parameter_count = (
        sum(w.size for w in network.coefs_)
        + sum(b.size for b in network.intercepts_)
    )

    print(
        "Nombre de parametres :",
        parameter_count
    )

    print("\n===== PERFORMANCES MLP =====")

    for key, value in mlp_metrics.items():
        print(key, ":", value)

    # =====================================
    # COMPARAISON DES MODELES
    # =====================================

    comparison = pd.concat(
        [
            comparison,
            pd.DataFrame([
                {
                    "model": "MLP",
                    **mlp_metrics
                }
            ])
        ],
        ignore_index=True
    )

    print("\n===== COMPARAISON DES MODELES =====")

    print(
        comparison.sort_values("RMSE")
        .to_string(index=False)
    )

    comparison.to_csv(
        OUT / "D05_mlp_metrics.csv",
        index=False
    )

    comparison.to_csv(
        OUT / "D05_initial_comparison.csv",
        index=False
    )

    # =====================================
    # SAUVEGARDE DES PREVISIONS
    # =====================================

    mlp_results = pd.DataFrame({
        "Date": dates_val.to_numpy(),
        "split": "validation",
        "actual": y_val.to_numpy(),
        "prediction": mlp_predictions,
        "naive_zero": naive_zero,
        "naive_last": naive_last
    })

    mlp_results.to_csv(
        OUT / "D05_mlp_predictions.csv",
        index=False
    )

    # =====================================
    # COURBE DE PERTE
    # =====================================

    loss_curve = pd.DataFrame({
        "epoch": range(
            1, len(network.loss_curve_) + 1
        ),
        "training_loss": network.loss_curve_
    })

    loss_curve.to_csv(
        OUT / "D05_mlp_loss_curve.csv",
        index=False
    )

    print("\n===== COURBE DE PERTE =====")

    print(
        loss_curve.tail().to_string(index=False)
    )

    # =====================================
    # GRAPHIQUES
    # =====================================

    plot_predictions(
        mlp_results,
        "MLP - Validation",
        figures / "D05_mlp_validation.png"
    )

    plot_mlp_loss(
        loss_curve,
        figures / "D05_mlp_loss_curve.png"
    )

    # =====================================
    # SAUVEGARDE DES HYPERPARAMETRES
    # =====================================

    mlp_config = {
        "model": "MLP",
        "hidden_layer_sizes": hidden_layers,
        "activation": "relu",
        "solver": "adam",
        "alpha": mlp_alpha,
        "learning_rate_init": mlp_learning_rate,
        "max_iter": max_iter,
        "batch_size": 32,
        "random_state": 42,
        "early_stopping": False,
        "shuffle": False,
        "input_standardization": True,
        "target_standardization": True,
        "actual_iterations": int(network.n_iter_),
        "parameter_count": int(parameter_count),
        "final_loss": float(network.loss_),
        "selection_status": "initial_configuration",
        "evaluation_period": "validation"
    }

    (OUT / "D05_mlp_config.json").write_text(
        json.dumps(mlp_config, indent=2),
        encoding="utf-8"
    )

    print("\n===== D05 : ETAPE 5 TERMINEE =====")
 
    # =====================================
    # ETAPE 6 : HYPERPARAMETER TUNING
    # =====================================

    print("\n===== D05 : HYPERPARAMETER TUNING =====")

    tuned = tune_all_models(
        X_train,
        y_train,
        X_val,
        y_val
    )

    all_tuning_results = []

    best_rows = []

    best_hyperparameters = {}

    optimized_predictions = []

    models_dir = OUT / "models"

    models_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # =====================================
    # RESULTATS PAR MODELE
    # =====================================

    for model_name, result in tuned.items():

        all_tuning_results.append(
            result["all_results"]
        )

        best_hyperparameters[model_name] = (
            result["params"]
        )

        best_rows.append(
            result["metrics"]
        )

        print(
            f"\n===== MEILLEUR {model_name} ====="
        )

        print(
            "Hyperparametres :",
            result["params"]
        )

        print(
            "MAE :",
            result["metrics"]["MAE"]
        )

        print(
            "RMSE :",
            result["metrics"]["RMSE"]
        )

        print(
            "Temps total de recherche :",
            result["metrics"]["search_time_s"]
        )

        print(
            "Convergence warning :",
            result["metrics"]["convergence_warning"]
        )

        # Sauvegarde du modele ajuste sur Train.
        joblib.dump(
            result["model"],
            models_dir / (
                f"D05_{model_name}_train.joblib"
            )
        )

        predictions_df = pd.DataFrame({
            "Date": dates_val.to_numpy(),
            "split": "validation",
            "model": model_name,
            "actual": y_val.to_numpy(),
            "prediction": result["predictions"]
        })

        optimized_predictions.append(
            predictions_df
        )

    # =====================================
    # TABLEAU DE TOUTES LES CONFIGURATIONS
    # =====================================

    tuning_table = pd.concat(
        all_tuning_results,
        ignore_index=True
    )

    tuning_table.to_csv(
        OUT / "D05_tuning_results.csv",
        index=False
    )

    best_table = pd.DataFrame(best_rows)

    best_table = best_table.sort_values(
        ["RMSE", "MAE"]
    )

    best_table.to_csv(
        OUT / "D05_best_models.csv",
        index=False
    )

    print("\n===== MEILLEURS MODELES =====")

    print(
        best_table[
            [
                "model",
                "MAE",
                "RMSE",
                "training_time_s",
                "prediction_time_s",
                "search_time_s",
                "convergence_warning"
            ]
        ].to_string(index=False)
    )

    # =====================================
    # SAUVEGARDE DES HYPERPARAMETRES
    # =====================================

    (OUT / "D05_best_hyperparameters.json").write_text(
        json.dumps(
            best_hyperparameters,
            indent=2
        ),
        encoding="utf-8"
    )

    pd.concat(
        optimized_predictions,
        ignore_index=True
    ).to_csv(
        OUT / "D05_optimized_validation_predictions.csv",
        index=False
    )

    # =====================================
    # AVANT / APRES OPTIMISATION
    # =====================================

    initial_table = comparison[
        comparison["model"].isin(
            best_hyperparameters.keys()
        )
    ][["model", "MAE", "RMSE"]].copy()

    initial_table = initial_table.rename(
        columns={
            "MAE": "initial_MAE",
            "RMSE": "initial_RMSE"
        }
    )

    optimized_table = best_table[
        ["model", "MAE", "RMSE"]
    ].rename(
        columns={
            "MAE": "optimized_MAE",
            "RMSE": "optimized_RMSE"
        }
    )

    optimization_comparison = initial_table.merge(
        optimized_table,
        on="model",
        validate="one_to_one"
    )

    optimization_comparison["RMSE_gain_pct"] = (
        100
        * (
            optimization_comparison["initial_RMSE"]
            - optimization_comparison["optimized_RMSE"]
        )
        / optimization_comparison["initial_RMSE"]
    )

    optimization_comparison.to_csv(
        OUT / "D05_optimization_comparison.csv",
        index=False
    )

    print("\n===== AVANT / APRES OPTIMISATION =====")

    print(
        optimization_comparison.to_string(
            index=False
        )
    )

    # =====================================
    # COMPARAISON AUX BASELINES
    # =====================================

    optimized_comparison = pd.concat(
        [
            comparison[
                comparison["model"].isin([
                    "Naif_zero",
                    "Naif_dernier"
                ])
            ],
            best_table[
                [
                    "model",
                    "MAE",
                    "RMSE",
                    "training_time_s",
                    "prediction_time_s"
                ]
            ]
        ],
        ignore_index=True
    )

    optimized_comparison = (
        optimized_comparison.sort_values(
            ["RMSE", "MAE"]
        )
    )

    optimized_comparison.to_csv(
        OUT / "D05_optimized_comparison.csv",
        index=False
    )

    print("\n===== COMPARAISON OPTIMISEE =====")

    print(
        optimized_comparison.to_string(
            index=False
        )
    )

    # =====================================
    # GRAPHIQUES
    # =====================================

    plot_tuning_results(
        tuning_table,
        figures / "D05_tuning_results.png"
    )

    plot_optimization_comparison(
        optimization_comparison,
        figures / "D05_optimization_comparison.png"
    )

    print(
        "\nNombre de configurations testees :",
        len(tuning_table)
    )

    print(
        "Temps total de recherche (s) :",
        best_table["search_time_s"].sum()
    )

    print("\nHyperparametres figes.")

    print("Aucune evaluation sur Test.")

    print("\n===== D05 : ETAPE 6 TERMINEE =====")

def run_final_evaluation():

    print("\n===== D05 : EVALUATION FINALE =====")

    figures = OUT / "figures"
    models_dir = OUT / "models"

    figures.mkdir(
        parents=True,
        exist_ok=True
    )

    # =====================================
    # CHARGEMENT DES DONNEES
    # =====================================

    df = pd.read_csv(
        DATA,
        parse_dates=["Date"]
    )

    features = build_features(df)

    datasets = split_features(features)

    # Hyperparametres deja selectionnes.
    best_hyperparameters = json.loads(
        (
            OUT / "D05_best_hyperparameters.json"
        ).read_text(encoding="utf-8")
    )

    # =====================================
    # PREVISIONS VALIDATION
    # =====================================

    validation_predictions = pd.read_csv(
        OUT / "D05_optimized_validation_predictions.csv",
        parse_dates=["Date"]
    )

    val = datasets["validation"]

    baseline_frames = []

    for name, predictions in {
        "Naif_zero": val["y"].to_numpy() * 0,
        "Naif_dernier": (
            val["X"]["xle_lag_1"].to_numpy()
        )
    }.items():

        baseline_frames.append(
            pd.DataFrame({
                "Date": val["dates"].to_numpy(),
                "split": "validation",
                "model": name,
                "actual": val["y"].to_numpy(),
                "prediction": predictions
            })
        )

    validation_predictions = pd.concat(
        [
            validation_predictions,
            *baseline_frames
        ],
        ignore_index=True
    )

    # =====================================
    # CALIBRATION DES REGIMES
    # =====================================

    thresholds = calibrate_regimes(features)

    regimes = assign_regimes(
        features,
        thresholds
    )

    (OUT / "D05_regime_thresholds.json").write_text(
        json.dumps(thresholds, indent=2),
        encoding="utf-8"
    )

    print("\nSeuils de volatilite :", thresholds)

    # =====================================
    # PREVISIONS D03
    # =====================================

    d03_predictions = load_d03_predictions(
        OUT / "D03_forecasts.csv"
    )

    # =====================================
    # EVALUATION FINALE D05
    # =====================================

    test_metrics, test_predictions = (
        evaluate_final_models(
            datasets,
            best_hyperparameters,
            models_dir
        )
    )

    test_metrics.to_csv(
        OUT / "D05_test_metrics.csv",
        index=False
    )

    test_predictions.to_csv(
        OUT / "D05_test_predictions.csv",
        index=False
    )

    # =====================================
    # ALIGNEMENT DES NEUF MODELES
    # =====================================

    all_predictions = pd.concat(
        [
            validation_predictions,
            test_predictions,
            d03_predictions
        ],
        ignore_index=True
    )

    aligned, alignment_audit = (
        align_predictions(all_predictions)
    )

    alignment_audit.to_csv(
        OUT / "D05_alignment_audit.csv",
        index=False
    )

    print("\n===== VERIFICATION DES DATES =====")

    print(
        alignment_audit.to_string(index=False)
    )

    # =====================================
    # COMPARAISON GLOBALE
    # =====================================

    global_table = build_global_comparison(
        aligned
    )

    global_table.to_csv(
        OUT / "D05_global_comparison.csv",
        index=False
    )

    print("\n===== COMPARAISON GLOBALE =====")

    print(
        global_table.to_string(index=False)
    )

    # =====================================
    # AJOUT DES REGIMES
    # =====================================

    aligned = aligned.merge(
        regimes[
            [
                "Date",
                "split",
                "xle_vol_20",
                "regime",
                "regime_transition",
                "shock"
            ]
        ],
        on=["Date", "split"],
        how="left",
        validate="many_to_one"
    )

    if aligned["regime"].isna().any():

        raise ValueError(
            "Regimes manquants."
        )

    aligned.to_csv(
        OUT / "D05_global_predictions.csv",
        index=False
    )

    # =====================================
    # ANALYSE PAR REGIME
    # =====================================

    regime_metrics = evaluate_regimes(
        aligned
    )

    regime_metrics.to_csv(
        OUT / "D05_regime_metrics.csv",
        index=False
    )

    print("\n===== PERFORMANCES PAR REGIME =====")

    print(
        regime_metrics.to_string(index=False)
    )

    # =====================================
    # ANALYSE DES CHOCS
    # =====================================

    shock_metrics = evaluate_shocks(
        aligned
    )

    shock_metrics.to_csv(
        OUT / "D05_shock_metrics.csv",
        index=False
    )

    print("\n===== PERFORMANCES PENDANT LES CHOCS =====")

    print(
        shock_metrics.to_string(index=False)
    )

    # =====================================
    # DEGRADATION DES PERFORMANCES
    # =====================================

    degradation = compute_degradation(
        regime_metrics
    )

    degradation.to_csv(
        OUT / "D05_degradation.csv",
        index=False
    )

    print("\n===== DEGRADATION DES MODELES =====")

    print(
        degradation.to_string(index=False)
    )

    # =====================================
    # GRAPHIQUES
    # =====================================

    plot_global_comparison(
        global_table,
        figures / "D05_global_comparison.png"
    )

    plot_regime_comparison(
        regime_metrics,
        figures / "D05_regime_comparison.png"
    )

    plot_degradation(
        degradation,
        figures / "D05_degradation.png"
    )

    print("\n===== D05 : ETAPE 7 TERMINEE =====")
 
# =====================================
# ETAPE 8 : VALIDATION FINALE
# =====================================

def run_final_validation():

    print("\n===== D05 : VALIDATION FINALE =====")

    figures = OUT / "figures"

    figures.mkdir(
        parents=True,
        exist_ok=True
    )

    # Environnement experimental.

    environment = save_environment(OUT)

    print("\n===== ENVIRONNEMENT =====")

    print("Python :", environment["python"])

    print(
        "Scikit-learn :",
        environment["libraries"]["scikit_learn"]
    )

    print(
        "Systeme :",
        environment["operating_system"]
    )

    # Verification automatique.

    checks = validate_d05(OUT)

    checks.to_csv(
        OUT / "D05_final_validation.csv",
        index=False
    )

    print("\n===== DETAIL DES CONTROLES =====")

    print(checks.to_string(index=False))

    # Rapport final.

    summary = write_validation_report(
        checks,
        OUT
    )

    # Graphique.

    plot_final_validation(
        checks,
        figures / "D05_final_validation.png"
    )

    # Synthese.

    print("\n===== SYNTHESE D05 =====")

    print("Total :", summary["total"])
    print("PASS :", summary["passed"])
    print("FAIL :", summary["failed"])
    print("WARNING :", summary["warnings"])
    print("Statut :", summary["status"])

    if summary["failed"] > 0:

        print("\nDes anomalies doivent etre corrigees.")

        raise SystemExit(1)

    elif summary["warnings"] > 0:

        print("\nControles satisfaits avec reserves.")

    else:

        print("\nTous les controles sont satisfaits.")

    print("\n===== D05 : ETAPE 8 TERMINEE =====")


# =====================================
# POINT D'ENTREE DU PROGRAMME
# =====================================

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description="D05 - Machine Learning"
    )

    modes = parser.add_mutually_exclusive_group()

    modes.add_argument(
        "--final",
        action="store_true",
        help="Evaluation finale sur Test"
    )

    modes.add_argument(
        "--validate",
        action="store_true",
        help="Validation finale du D05"
    )

    args = parser.parse_args()

    if args.validate:

        run_final_validation()

    elif args.final:

        run_final_evaluation()

    else:

        main()

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--final",
        action="store_true",
        help="Evaluation finale sur Test"
    )

    args = parser.parse_args()

    if args.final:
        run_final_evaluation()
    else:
        main()