
"""Validation finale du module de risque D04."""

import numpy as np
import pandas as pd


def validate_d04(risk, params, test_params, output):

    checks = []

    def add_check(name, condition):

        checks.append({
            "verification": name,
            "status": (
                "PASS" if bool(condition) else "FAIL"
            )
        })

    # =====================================
    # 1. VALIDATION DES DONNEES
    # =====================================

    dates = pd.to_datetime(risk["Date"])

    add_check(
        "Absence de dates manquantes",
        dates.notna().all()
    )

    add_check(
        "Absence de dates dupliquees",
        not dates.duplicated().any()
    )

    add_check(
        "Ordre chronologique",
        dates.is_monotonic_increasing
    )

    add_check(
        "Splits autorises",
        risk["split"].isin(
            ["validation", "test"]
        ).all()
    )

    validation = risk[
        risk["split"] == "validation"
    ]

    test = risk[
        risk["split"] == "test"
    ]

    add_check(
        "Validation non vide",
        len(validation) > 0
    )

    add_check(
        "Test non vide",
        len(test) > 0
    )

    add_check(
        "Dates validation conformes",
        len(validation) > 0
        and pd.to_datetime(
            validation["Date"]
        ).between(
            "2023-01-01", "2024-12-31"
        ).all()
    )

    add_check(
        "Dates test conformes",
        len(test) > 0
        and pd.to_datetime(
            test["Date"]
        ).between(
            "2025-01-01", "2026-10-30"
        ).all()
    )

    # =====================================
    # 2. VALIDATION DU MODELE GARCH
    # =====================================

    for name, model in [
        ("Train", params),
        ("Train + validation", test_params)
    ]:

        add_check(
            f"Convergence GARCH {name}",
            model["converged"]
        )

        add_check(
            f"Omega positif {name}",
            model["omega"] > 0
        )

        add_check(
            f"Alpha positif ou nul {name}",
            model["alpha"] >= 0
        )

        add_check(
            f"Beta positif ou nul {name}",
            model["beta"] >= 0
        )

        add_check(
            f"Stationnarite variance {name}",
            model["persistence"] < 1
        )

    # =====================================
    # 3. COHERENCE DES UNITES
    # =====================================

    columns = [
        "return_real",
        "variance_forecast",
        "volatility_forecast",
        "volatility_annualized",
        "realized_variance_proxy",
        "loss_real",
        "VaR_95",
        "VaR_99",
        "ES_95",
        "ES_99"
    ]

    add_check(
        "Valeurs numeriques finies",
        np.isfinite(
            risk[columns].to_numpy()
        ).all()
    )

    add_check(
        "Variances strictement positives",
        (risk["variance_forecast"] > 0).all()
    )

    add_check(
        "Volatilites strictement positives",
        (risk["volatility_forecast"] > 0).all()
    )

    add_check(
        "Variance = volatilite au carre",
        np.allclose(
            risk["variance_forecast"],
            risk["volatility_forecast"] ** 2
        )
    )

    add_check(
        "Annualisation correcte",
        np.allclose(
            risk["volatility_annualized"],
            risk["volatility_forecast"]
            * np.sqrt(252)
        )
    )

    add_check(
        "Variance observee = rendement au carre",
        np.allclose(
            risk["realized_variance_proxy"],
            risk["return_real"] ** 2
        )
    )

    add_check(
        "Perte = rendement oppose",
        np.allclose(
            risk["loss_real"],
            -risk["return_real"]
        )
    )

    # =====================================
    # 4. VALIDATION VAR ET ES
    # =====================================

    for level in [95, 99]:

        add_check(
            f"VaR {level} positive",
            (risk[f"VaR_{level}"] > 0).all()
        )

        add_check(
            f"ES {level} superieure a VaR",
            (
                risk[f"ES_{level}"]
                >= risk[f"VaR_{level}"]
            ).all()
        )

        expected_violations = (
            risk["loss_real"]
            > risk[f"VaR_{level}"]
        ).astype(int)

        add_check(
            f"Depassements VaR {level} corrects",
            np.array_equal(
                risk[f"violation_{level}"],
                expected_violations
            )
        )

    add_check(
        "VaR 99 superieure a VaR 95",
        (risk["VaR_99"] >= risk["VaR_95"]).all()
    )

    add_check(
        "ES 99 superieure a ES 95",
        (risk["ES_99"] >= risk["ES_95"]).all()
    )

    add_check(
        "Coherence des depassements",
        (
            risk["violation_99"]
            <= risk["violation_95"]
        ).all()
    )

    # =====================================
    # 5. VERIFICATION DES LIVRABLES
    # =====================================

    required_files = [
        "D04_arch_lm.json",
        "D04_garch_parameters.json",
        "D04_garch_summary.txt",
        "D04_garch_test_parameters.json",
        "D04_volatility_forecasts.csv",
        "D04_diagnostics.json",
        "D04_arch_comparison.csv",
        "D04_var_es.csv",
        "D04_volatility_metrics.csv",
        "D04_risk_backtesting.csv",

        "figures/D04_volatility_validation.png",
        "figures/D04_volatility_test.png",

        "figures/D04_diagnostics_train.png",
        "figures/D04_diagnostics_refit.png",

        "figures/D04_VaR_ES_95_validation.png",
        "figures/D04_VaR_ES_95_test.png",

        "figures/D04_VaR_ES_99_validation.png",
        "figures/D04_VaR_ES_99_test.png",

        "figures/D04_backtesting.png"
    ]

    for filename in required_files:

        path = output / filename

        add_check(
            f"Livrable : {filename}",
            path.is_file()
            and path.stat().st_size > 0
        )

    return pd.DataFrame(checks)
