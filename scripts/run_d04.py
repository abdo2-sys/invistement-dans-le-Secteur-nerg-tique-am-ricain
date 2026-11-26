
"""D04 - Module de risque.
Lancer : python -m scripts.run_d04
"""
from src.risk.var_es import compute_var_es
from src.risk.plots import plot_var_es
from pathlib import Path
import json
import pandas as pd
from src.risk.backtesting import build_backtesting_tables
from src.risk.plots import plot_backtesting
from src.risk.arch_lm import test_arch_lm
from src.risk.garch import fit_garch, garch_parameters
from src.risk.forecast import forecast_volatility
from src.risk.diagnostics import garch_diagnostics
from src.risk.plots import plot_volatility, plot_diagnostics

from src.risk.validation import validate_d04
ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/processed/XLE_SPY_daily.csv"
OUT = ROOT / "reports"


def main():

    df = pd.read_csv(DATA, parse_dates=["Date"])
    df = df.sort_values("Date")

    train = df[df["split"] == "train"].copy()

    returns = train["xle_return_log"].dropna()

    residuals = returns - 0.0

    OUT.mkdir(parents=True, exist_ok=True)

    figures = OUT / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    # =====================================
    # ETAPE 1 : ARCH-LM
    # =====================================

    result = test_arch_lm(residuals, lags=10)

    print("\n===== D04 : TEST ARCH-LM =====")

    print("Nombre d'observations :", len(residuals))
    print("Statistique LM :", result["lm_statistic"])
    print("P-value :", result["lm_pvalue"])

    if result["arch_effect"]:
        print("H0 rejetée : présence d'effets ARCH.")
    else:
        print("H0 non rejetée.")

    (OUT / "D04_arch_lm.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8"
    )

    # =====================================
    # ETAPE 2 : GARCH(1,1)
    # =====================================

    print("\n===== D04 : GARCH(1,1) =====")

    fitted = fit_garch(residuals)

    print(fitted.summary())

    params = garch_parameters(fitted)

    print("\nParamètres estimés :")

    print("Omega :", params["omega"])
    print("Alpha :", params["alpha"])
    print("Beta :", params["beta"])

    print(
        "Persistance Alpha + Beta :",
        params["persistence"]
    )

    print("Convergence :", params["converged"])

    if params["stationary_variance"]:
        print("Condition de stationnarité satisfaite.")
    else:
        print("Condition de stationnarité non satisfaite.")

    (OUT / "D04_garch_parameters.json").write_text(
        json.dumps(params, indent=2),
        encoding="utf-8"
    )

    (OUT / "D04_garch_summary.txt").write_text(
        fitted.summary().as_text(),
        encoding="utf-8"
    )

    if not params["converged"]:
        raise RuntimeError("GARCH train non convergent.")

    # =====================================
    # ETAPE 3 : PREVISION DE VOLATILITE
    # =====================================

    print("\n===== D04 : PREVISION DE VOLATILITE =====")

    validation = df[
        df["split"] == "validation"
    ].dropna(subset=["xle_return_log"]).copy()

    test = df[
        df["split"] == "test"
    ].dropna(subset=["xle_return_log"]).copy()

    # Prévisions de validation.
    validation_forecasts = forecast_volatility(
        fitted,
        validation
    )

    # Réestimation sur train + validation.
    history = pd.concat(
        [train, validation],
        ignore_index=True
    ).sort_values("Date")

    history_returns = history[
        "xle_return_log"
    ].dropna()

    fitted_test = fit_garch(history_returns)

    test_params = garch_parameters(fitted_test)

    if not test_params["converged"]:
        raise RuntimeError("GARCH test non convergent.")

    (OUT / "D04_garch_test_parameters.json").write_text(
        json.dumps(test_params, indent=2),
        encoding="utf-8"
    )

    # Prévisions de test.
    test_forecasts = forecast_volatility(
        fitted_test,
        test
    )

    forecasts = pd.concat(
        [validation_forecasts, test_forecasts],
        ignore_index=True
    )

    forecasts.to_csv(
        OUT / "D04_volatility_forecasts.csv",
        index=False
    )

    # Graphiques de volatilité.
    plot_volatility(
        validation_forecasts,
        figures / "D04_volatility_validation.png"
    )

    plot_volatility(
        test_forecasts,
        figures / "D04_volatility_test.png"
    )

    print("Observations validation :", len(validation))
    print("Observations test :", len(test))

    print("\nParamètres GARCH test :")
    print(test_params)

    print("\nPremières prévisions :")
    print(test_forecasts.head().to_string(index=False))

    print("\nVolatilité journalière moyenne (%) :")

    print(
        test_forecasts["volatility_forecast"].mean() * 100
    )

    print("\nPrévisions et graphiques sauvegardés.")

    # =====================================
    # ETAPE 4 : DIAGNOSTICS GARCH
    # =====================================

    print("\n===== D04 : DIAGNOSTICS GARCH =====")

    diagnostics_train = garch_diagnostics(
        fitted,
        lags=10
    )

    diagnostics_refit = garch_diagnostics(
        fitted_test,
        lags=10
    )

    diagnostics = {
        "train": diagnostics_train,
        "train_validation": diagnostics_refit
    }

    print("\nDiagnostics du modèle train :")

    for key, value in diagnostics_train.items():
        print(key, ":", value)

    print("\nDiagnostics du modèle réestimé :")

    for key, value in diagnostics_refit.items():
        print(key, ":", value)

    # Comparaison ARCH-LM avant et après GARCH.

    print("\n===== COMPARAISON ARCH-LM =====")

    print(
        "P-value avant GARCH :",
        result["lm_pvalue"]
    )

    print(
        "P-value après GARCH :",
        diagnostics_train["arch_lm_pvalue"]
    )

    if diagnostics_train["remaining_arch_effect"]:
        print("Des effets ARCH restent présents.")
    else:
        print("Effets ARCH restants non significatifs.")

    # Sauvegarde des diagnostics.

    (OUT / "D04_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2),
        encoding="utf-8"
    )

    comparison = pd.DataFrame([
        {
            "model": "Avant GARCH",
            "arch_lm_pvalue": result["lm_pvalue"],
            "arch_effect": result["arch_effect"]
        },
        {
            "model": "Apres GARCH",
            "arch_lm_pvalue": (
                diagnostics_train["arch_lm_pvalue"]
            ),
            "arch_effect": (
                diagnostics_train["remaining_arch_effect"]
            )
        }
    ])

    comparison.to_csv(
        OUT / "D04_arch_comparison.csv",
        index=False
    )

    # Graphiques de diagnostic.

    plot_diagnostics(
        fitted,
        figures / "D04_diagnostics_train.png"
    )

    plot_diagnostics(
        fitted_test,
        figures / "D04_diagnostics_refit.png"
    )

    print("\nDiagnostics sauvegardés.")

    print("\n===== D04 : ETAPES 1 A 4 TERMINEES =====")
 
    # =====================================
    # ETAPE 5 : VaR ET ES
    # =====================================

    print("\n===== D04 : VaR ET ES =====")

    risk = compute_var_es(forecasts)

    risk.to_csv(
        OUT / "D04_var_es.csv",
        index=False
    )

    risk_validation = risk[
        risk["split"] == "validation"
    ].copy()

    risk_test = risk[
        risk["split"] == "test"
    ].copy()

    for level in [95, 99]:

        plot_var_es(
            risk_validation,
            figures / f"D04_VaR_ES_{level}_validation.png",
            level=level
        )

        plot_var_es(
            risk_test,
            figures / f"D04_VaR_ES_{level}_test.png",
            level=level
        )

        print(f"\n===== RISQUE A {level}% =====")

        print(
            "VaR moyenne test (%) :",
            risk_test[f"VaR_{level}"].mean() * 100
        )

        print(
            "ES moyenne test (%) :",
            risk_test[f"ES_{level}"].mean() * 100
        )

        print(
            "Nombre de dépassements :",
            risk_test[f"violation_{level}"].sum()
        )

        print(
            "Taux de dépassement (%) :",
            risk_test[f"violation_{level}"].mean() * 100
        )

    print("\nVaR et ES sauvegardées.")


    # =====================================
    # ETAPE 6 : BACKTESTING
    # =====================================

    print("\n===== D04 : BACKTESTING =====")

    volatility_table, risk_table = (
        build_backtesting_tables(risk)
    )

    # Sauvegarde des tableaux.
    volatility_table.to_csv(
        OUT / "D04_volatility_metrics.csv",
        index=False
    )

    risk_table.to_csv(
        OUT / "D04_risk_backtesting.csv",
        index=False
    )

    # Graphique de comparaison.
    plot_backtesting(
        risk_table,
        figures / "D04_backtesting.png"
    )

    print("\n===== VERIFICATION VOLATILITE =====")

    print(
        volatility_table.to_string(index=False)
    )

    print("\n===== VERIFICATION VaR =====")

    columns_var = [
        "period",
        "confidence",
        "observations",
        "expected_violations",
        "observed_violations",
        "expected_rate_pct",
        "observed_rate_pct",
        "kupiec_pvalue",
        "christoffersen_pvalue",
        "conditional_coverage_pvalue",
        "binomial_exact_pvalue"
    ]

    print(
        risk_table[columns_var].to_string(index=False)
    )

    print("\n===== VERIFICATION ES =====")

    columns_es = [
        "period",
        "confidence",
        "mean_exceeded_loss_pct",
        "mean_es_on_violations_pct",
        "es_gap_pct",
        "es_calibration_pct"
    ]

    print(
        risk_table[columns_es].to_string(index=False)
    )

    print("\nBacktesting sauvegardé.")
    print("reports/D04_volatility_metrics.csv")
    print("reports/D04_risk_backtesting.csv")
    print("reports/figures/D04_backtesting.png")

    # =====================================
    # ETAPE 7 : VALIDATION FINALE
    # =====================================

    print("\n===== D04 : VALIDATION FINALE =====")

    final_checks = validate_d04(
        risk,
        params,
        test_params,
        OUT
    )

    final_checks.to_csv(
        OUT / "D04_final_validation.csv",
        index=False
    )

    print(final_checks.to_string(index=False))

    total = len(final_checks)

    passed = int(
        (final_checks["status"] == "PASS").sum()
    )

    failed = total - passed

    print("\n===== SYNTHESE FINALE =====")

    print("Nombre de verifications :", total)
    print("Verifications reussies :", passed)
    print("Verifications echouees :", failed)

    print(
        "Taux de conformite technique (%) :",
        round(passed / total * 100, 2)
    )

    if failed == 0:

        print("D04 : CONTROLES TECHNIQUES REUSSIS")

    else:

        print("D04 : CORRECTIONS NECESSAIRES")

        print(
            final_checks[
                final_checks["status"] == "FAIL"
            ].to_string(index=False)
        )

    print("\nRapport de validation sauvegarde.")
    print("reports/D04_final_validation.csv")

if __name__ == "__main__":
    main()
