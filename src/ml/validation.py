
"""D05 - Validation finale du livrable."""

import json
import numpy as np
import pandas as pd

from sklearn.model_selection import ParameterGrid

from src.ml.features import FEATURES, TARGET
from src.ml.tuning import PARAM_GRIDS
from src.ml.comparison import EXPECTED_MODELS
from src.ml.evaluation import compute_metrics
from src.ml.regimes import (
    calibrate_regimes,
    assign_regimes
)


def validate_d05(output):

    checks = []

    def check(category, name, condition, details=""):

        checks.append({
            "category": category,
            "verification": name,
            "status": "PASS" if condition else "FAIL",
            "details": str(details)
        })

    def warning(category, name, details):

        checks.append({
            "category": category,
            "verification": name,
            "status": "WARNING",
            "details": str(details)
        })

    # =====================================
    # 1. VERIFICATION DES LIVRABLES
    # =====================================

    required_files = [

        # Feature Engineering
        "D05_features.csv",
        "D05_dataset_summary.csv",
        "D05_features_metadata.json",

        # Ridge
        "D05_ridge_metrics.csv",
        "D05_ridge_predictions.csv",
        "D05_ridge_coefficients.csv",
        "D05_ridge_config.json",

        # Decision Tree
        "D05_tree_metrics.csv",
        "D05_tree_predictions.csv",
        "D05_tree_importance.csv",
        "D05_tree_config.json",

        # Gradient Boosting
        "D05_boosting_metrics.csv",
        "D05_boosting_predictions.csv",
        "D05_boosting_importance.csv",
        "D05_boosting_learning_curve.csv",
        "D05_boosting_config.json",

        # MLP
        "D05_mlp_metrics.csv",
        "D05_mlp_predictions.csv",
        "D05_mlp_loss_curve.csv",
        "D05_mlp_config.json",

        # Tuning
        "D05_initial_comparison.csv",
        "D05_tuning_results.csv",
        "D05_best_models.csv",
        "D05_best_hyperparameters.json",
        "D05_optimized_validation_predictions.csv",
        "D05_optimization_comparison.csv",
        "D05_optimized_comparison.csv",

        # Evaluation finale
        "D05_test_metrics.csv",
        "D05_test_predictions.csv",
        "D05_alignment_audit.csv",
        "D05_global_comparison.csv",
        "D05_global_predictions.csv",
        "D05_regime_thresholds.json",
        "D05_regime_metrics.csv",
        "D05_shock_metrics.csv",
        "D05_degradation.csv",

        # Graphiques
        "figures/D05_ridge_validation.png",
        "figures/D05_ridge_coefficients.png",

        "figures/D05_tree_validation.png",
        "figures/D05_tree_importance.png",
        "figures/D05_tree_structure.png",

        "figures/D05_boosting_validation.png",
        "figures/D05_boosting_importance.png",
        "figures/D05_boosting_learning_curve.png",

        "figures/D05_mlp_validation.png",
        "figures/D05_mlp_loss_curve.png",

        "figures/D05_tuning_results.png",
        "figures/D05_optimization_comparison.png",

        "figures/D05_global_comparison.png",
        "figures/D05_regime_comparison.png",
        "figures/D05_degradation.png"
    ]

    ml_models = [
        "Ridge",
        "Decision_Tree",
        "Gradient_Boosting",
        "MLP"
    ]

    for model in ml_models:

        required_files.extend([
            f"models/D05_{model}_train.joblib",
            f"models/D05_{model}_final.joblib"
        ])

    missing_files = []

    for filename in required_files:

        path = output / filename

        exists = (
            path.is_file()
            and path.stat().st_size > 0
        )

        check(
            "Livrables",
            filename,
            exists
        )

        if not exists:
            missing_files.append(filename)

    # Arret des controles de contenu si
    # des fichiers indispensables manquent.

    if missing_files:

        return pd.DataFrame(checks)

    # =====================================
    # 2. CHARGEMENT DES RESULTATS
    # =====================================

    features = pd.read_csv(
        output / "D05_features.csv",
        parse_dates=["Date"]
    )

    tuning = pd.read_csv(
        output / "D05_tuning_results.csv"
    )

    best = pd.read_csv(
        output / "D05_best_models.csv"
    )

    predictions = pd.read_csv(
        output / "D05_global_predictions.csv",
        parse_dates=["Date"]
    )

    comparison = pd.read_csv(
        output / "D05_global_comparison.csv"
    )

    alignment = pd.read_csv(
        output / "D05_alignment_audit.csv"
    )

    test_metrics = pd.read_csv(
        output / "D05_test_metrics.csv"
    )

    hyperparameters = json.loads(
        (
            output / "D05_best_hyperparameters.json"
        ).read_text(encoding="utf-8")
    )

    thresholds = json.loads(
        (
            output / "D05_regime_thresholds.json"
        ).read_text(encoding="utf-8")
    )

    metadata = json.loads(
        (
            output / "D05_features_metadata.json"
        ).read_text(encoding="utf-8")
    )

    # =====================================
    # 3. FEATURE ENGINEERING
    # =====================================

    check(
        "Features",
        "Nombre de variables explicatives",
        len(FEATURES) == 10,
        len(FEATURES)
    )

    check(
        "Features",
        "Presence des variables",
        set(FEATURES + [TARGET]).issubset(
            features.columns
        )
    )

    check(
        "Features",
        "Dates valides",
        features["Date"].notna().all()
    )

    check(
        "Features",
        "Absence de doublons",
        not features["Date"].duplicated().any()
    )

    check(
        "Features",
        "Ordre chronologique",
        features["Date"].is_monotonic_increasing
    )

    check(
        "Features",
        "Valeurs numeriques finies",
        np.isfinite(
            features[FEATURES + [TARGET]]
            .to_numpy(dtype=float)
        ).all()
    )

    check(
        "Features",
        "Cible en rendement logarithmique decimal",
        metadata.get("return_unit")
        == "decimal log return"
    )

    check(
        "Features",
        "Horizon de prevision documente",
        metadata.get("forecast_horizon")
        == "1 trading session"
    )

    check(
        "Features",
        "Information disponible jusqu'a t-1",
        metadata.get("information_available_until")
        == "t-1"
    )

    # =====================================
    # 4. SEPARATION CHRONOLOGIQUE
    # =====================================

    periods = {
        "train": (
            "2018-01-01",
            "2022-12-31"
        ),
        "validation": (
            "2023-01-01",
            "2024-12-31"
        ),
        "test": (
            "2025-01-01",
            "2026-10-30"
        )
    }

    check(
        "Chronologie",
        "Splits autorises",
        set(features["split"]) == set(periods)
    )

    for period, (start, end) in periods.items():

        subset = features[
            features["split"] == period
        ]

        check(
            "Chronologie",
            f"{period} non vide",
            len(subset) > 0,
            len(subset)
        )

        check(
            "Chronologie",
            f"Dates conformes - {period}",
            len(subset) > 0
            and subset["Date"].between(
                start, end
            ).all()
        )

    # =====================================
    # 5. HYPERPARAMETRES
    # =====================================

    check(
        "Tuning",
        "Nombre total de configurations",
        len(tuning) == 27,
        len(tuning)
    )

    check(
        "Tuning",
        "Selection sur validation uniquement",
        set(tuning["selection_period"])
        == {"validation"}
    )

    check(
        "Tuning",
        "Quatre modeles optimises",
        set(tuning["model"]) == set(ml_models)
    )

    check(
        "Tuning",
        "Hyperparametres sauvegardes",
        set(hyperparameters) == set(ml_models)
    )

    check(
        "Tuning",
        "Un meilleur resultat par modele",
        len(best) == 4
        and set(best["model"]) == set(ml_models)
        and not best["model"].duplicated().any()
    )

    for model in ml_models:

        subset = tuning[
            tuning["model"] == model
        ]

        expected_grid = {
            json.dumps(p, sort_keys=True)
            for p in ParameterGrid(
                PARAM_GRIDS[model]
            )
        }

        actual_grid = {
            json.dumps(
                json.loads(p),
                sort_keys=True
            )
            for p in subset["hyperparameters"]
        }

        check(
            "Tuning",
            f"Grille conforme - {model}",
            actual_grid == expected_grid
            and len(subset) == len(expected_grid)
        )

        selected = best[
            best["model"] == model
        ]

        if subset.empty or len(selected) != 1:

            check(
                "Tuning",
                f"Selection valide - {model}",
                False
            )

            continue

        selected = selected.iloc[0]

        optimal = subset.sort_values(
            ["RMSE", "MAE"]
        ).iloc[0]

        check(
            "Tuning",
            f"RMSE minimal - {model}",
            np.isclose(
                selected["RMSE"],
                optimal["RMSE"],
                rtol=1e-8,
                atol=1e-12
            )
        )

        check(
            "Tuning",
            f"MAE de selection - {model}",
            np.isclose(
                selected["MAE"],
                optimal["MAE"],
                rtol=1e-8,
                atol=1e-12
            )
        )

        check(
            "Tuning",
            f"Configuration figee - {model}",
            hyperparameters.get(model)
            == json.loads(
                selected["hyperparameters"]
            )
        )

    # =====================================
    # 6. TEMPS DE CALCUL
    # =====================================

    for column in [
        "training_time_s",
        "prediction_time_s"
    ]:

        values = tuning[column].to_numpy(
            dtype=float
        )

        check(
            "Calcul",
            f"Temps valide - {column}",
            np.isfinite(values).all()
            and (values >= 0).all()
        )

    search_times = best[
        "search_time_s"
    ].to_numpy(dtype=float)

    check(
        "Calcul",
        "Temps de recherche disponibles",
        np.isfinite(search_times).all()
        and (search_times >= 0).all()
    )

    final_ml = test_metrics[
        test_metrics["model"].isin(ml_models)
    ]

    final_times = final_ml[
        [
            "training_time_s",
            "prediction_time_s"
        ]
    ].to_numpy(dtype=float)

    check(
        "Calcul",
        "Temps de calcul sur Test",
        len(final_ml) == 4
        and np.isfinite(final_times).all()
        and (final_times >= 0).all()
    )

    # =====================================
    # 7. COMPARAISON DES MODELES
    # =====================================

    check(
        "Comparaison",
        "Neuf modeles presents",
        set(predictions["model"])
        == set(EXPECTED_MODELS)
    )

    check(
        "Comparaison",
        "Absence de predictions dupliquees",
        not predictions.duplicated(
            ["Date", "split", "model"]
        ).any()
    )

    check(
        "Comparaison",
        "Predictions numeriques finies",
        np.isfinite(
            predictions[
                ["actual", "prediction"]
            ].to_numpy(dtype=float)
        ).all()
    )

    check(
        "Comparaison",
        "Dix-huit lignes de comparaison",
        len(comparison) == 18
        and not comparison.duplicated(
            ["split", "model"]
        ).any()
    )

    for period in ["validation", "test"]:

        subset = predictions[
            predictions["split"] == period
        ]

        check(
            "Comparaison",
            f"Neuf modeles - {period}",
            set(subset["model"])
            == set(EXPECTED_MODELS)
        )

        start, end = periods[period]

        check(
            "Comparaison",
            f"Dates conformes - {period}",
            len(subset) > 0
            and subset["Date"].between(
                start, end
            ).all()
        )

        date_sets = [
            set(
                subset.loc[
                    subset["model"] == model,
                    "Date"
                ]
            )
            for model in EXPECTED_MODELS
        ]

        check(
            "Comparaison",
            f"Dates communes - {period}",
            bool(date_sets[0])
            and all(
                dates == date_sets[0]
                for dates in date_sets
            )
        )

        ranges = subset.groupby(
            "Date"
        )["actual"].agg(["min", "max"])

        check(
            "Comparaison",
            f"Cible commune - {period}",
            len(ranges) > 0
            and np.allclose(
                ranges["min"],
                ranges["max"],
                rtol=1e-8,
                atol=1e-10
            )
        )

    # Verification de la cible avec les features.

    reference = predictions.merge(
        features[
            ["Date", "split", TARGET, "xle_lag_1"]
        ],
        on=["Date", "split"],
        how="left",
        validate="many_to_one"
    )

    check(
        "Comparaison",
        "Cible conforme aux donnees",
        np.allclose(
            reference["actual"],
            reference[TARGET],
            rtol=1e-8,
            atol=1e-10
        )
    )

    # =====================================
    # 8. BASELINES COMMUNES
    # =====================================

    zero = reference[
        reference["model"] == "Naif_zero"
    ]

    check(
        "Baselines",
        "Naif zero correct",
        len(zero) > 0
        and np.allclose(
            zero["prediction"], 0
        )
    )

    last = reference[
        reference["model"] == "Naif_dernier"
    ]

    check(
        "Baselines",
        "Naif dernier rendement correct",
        len(last) > 0
        and np.allclose(
            last["prediction"],
            last["xle_lag_1"]
        )
    )

    # =====================================
    # 9. RECALCUL DES METRIQUES
    # =====================================

    for (period, model), subset in (
        predictions.groupby(
            ["split", "model"]
        )
    ):

        calculated = compute_metrics(
            subset["actual"],
            subset["prediction"]
        )

        saved = comparison[
            (comparison["split"] == period)
            & (comparison["model"] == model)
        ]

        if len(saved) != 1:

            check(
                "Metriques",
                f"{period} - {model}",
                False
            )

            continue

        saved = saved.iloc[0]

        consistent = (
            np.isclose(
                calculated["MAE"],
                saved["MAE"],
                rtol=1e-8,
                atol=1e-12
            )
            and np.isclose(
                calculated["RMSE"],
                saved["RMSE"],
                rtol=1e-8,
                atol=1e-12
            )
            and saved["observations"]
            == len(subset)
        )

        check(
            "Metriques",
            f"MAE/RMSE - {period} - {model}",
            consistent
        )

    check(
        "Metriques",
        "RMSE superieur ou egal au MAE",
        (
            comparison["RMSE"] + 1e-12
            >= comparison["MAE"]
        ).all()
    )

    # =====================================
    # 10. REGIMES DE VOLATILITE
    # =====================================

    expected_thresholds = calibrate_regimes(
        features
    )

    check(
        "Regimes",
        "Calibration sur Train",
        thresholds.get("calibration_period")
        == "train"
    )

    for name in [
        "q33",
        "q67",
        "shock_threshold"
    ]:

        check(
            "Regimes",
            f"Seuil conforme - {name}",
            np.isclose(
                thresholds[name],
                expected_thresholds[name],
                rtol=1e-8,
                atol=1e-12
            )
        )

    check(
        "Regimes",
        "Ordre des seuils",
        0 <= thresholds["q33"]
        <= thresholds["q67"]
    )

    check(
        "Regimes",
        "Regimes autorises",
        predictions["regime"].notna().all()
        and set(
            predictions["regime"]
        ).issubset({
            "Faible",
            "Modere",
            "Fort"
        })
    )

    expected_regimes = assign_regimes(
        features,
        expected_thresholds
    )

    regime_reference = predictions.merge(
        expected_regimes[
            [
                "Date",
                "split",
                "regime",
                "shock"
            ]
        ],
        on=["Date", "split"],
        suffixes=("_saved", "_expected"),
        how="left",
        validate="many_to_one"
    )

    check(
        "Regimes",
        "Classification reproductible",
        (
            regime_reference["regime_saved"]
            == regime_reference["regime_expected"]
        ).all()
    )

    check(
        "Regimes",
        "Identification des chocs reproductible",
        (
            regime_reference["shock_saved"]
            == regime_reference["shock_expected"]
        ).all()
    )

    # =====================================
    # 11. AVERTISSEMENTS SCIENTIFIQUES
    # =====================================

    excluded = alignment[
        "excluded_dates"
    ].sum()

    if excluded > 0:

        warning(
            "Alignement",
            "Dates exclues de la comparaison",
            excluded
        )

    for _, row in best.iterrows():

        if str(
            row["convergence_warning"]
        ).lower() == "true":

            warning(
                "Convergence",
                row["model"],
                "Avertissement pendant le tuning"
            )

    for _, row in final_ml.iterrows():

        if str(
            row["convergence_warning"]
        ).lower() == "true":

            warning(
                "Convergence",
                row["model"],
                "Avertissement au reentrainement final"
            )

    test_dates = predictions[
        predictions["split"] == "test"
    ].drop_duplicates("Date")

    shock_count = int(
        test_dates["shock"].sum()
    )

    if shock_count < 30:

        warning(
            "Regimes",
            "Nombre limite de chocs",
            f"{shock_count} seances sur Test"
        )

    for regime in [
        "Faible",
        "Modere",
        "Fort"
    ]:

        count = int(
            (test_dates["regime"] == regime)
            .sum()
        )

        if count < 30:

            warning(
                "Regimes",
                f"Echantillon limite - {regime}",
                f"{count} seances"
            )

    return pd.DataFrame(checks)
