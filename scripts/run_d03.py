
"""Lancer : python -m scripts.run_d03 (après D02)."""

from datetime import datetime, timezone
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.models.naive import predict_zero, predict_last_return
from src.models.arima import fit_arima
from src.models.sarima import fit_sarima
from src.models.sarimax import fit_sarimax
from src.models.temporal import walk_forward
from src.models.evaluation import metrics
from src.models.diagnostics import diagnostic_series, diagnostic_residuals


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/XLE_SPY_daily.csv"
OUT = ROOT / "reports"


def load_data(path=DATA):
    if not path.exists():
        raise FileNotFoundError(
            f"{path} absent : exécuter D02 en premier"
        )

    df = (
        pd.read_csv(path, parse_dates=["Date"])
        .sort_values("Date")
        .reset_index(drop=True)
    )

    required = {
        "Date",
        "xle_return_log",
        "spy_return_log",
        "split"
    }

    if not required.issubset(df.columns):
        raise ValueError(
            f"Colonnes manquantes : {required - set(df.columns)}"
        )

    if df["Date"].duplicated().any():
        raise ValueError("Dates dupliquées")

    allowed = {"train", "validation", "test", "outside"}

    if not set(df["split"].dropna()).issubset(allowed):
        raise ValueError("Split inconnu")

    # SPY(t-1) est connu avant la séance t.
    df["spy_lag1"] = df["spy_return_log"].shift(1)

    df = df.dropna(
        subset=["xle_return_log", "spy_lag1"]
    ).copy()

    if not all(
        df["split"].eq(s).any()
        for s in ["train", "validation", "test"]
    ):
        raise ValueError(
            "Il faut train, validation et test dans le D02"
        )

    return df


def model_fit(name, train):
    y = train["xle_return_log"].reset_index(drop=True)
    x = train[["spy_lag1"]].reset_index(drop=True)

    if name == "ARIMA":
        return fit_arima(y)

    if name == "SARIMA":
        return fit_sarima(y)

    if name == "SARIMAX":
        return fit_sarimax(y, x)

    raise ValueError(f"Modèle inconnu : {name}")


def predict_period(name, train, future):

    if name == "Naif":
        return predict_zero(len(future)), None

    if name == "Naif_Dernier":
        return predict_last_return(
            train["xle_return_log"],
            future["xle_return_log"]
        ), None

    fitted = model_fit(name, train)

    y = future["xle_return_log"].reset_index(drop=True)

    x = (
        future[["spy_lag1"]].reset_index(drop=True)
        if name == "SARIMAX"
        else None
    )

    return walk_forward(fitted, y, x), fitted


def main():
    df = load_data()

    train = df[df["split"] == "train"].copy()
    validation = df[df["split"] == "validation"].copy()
    test = df[df["split"] == "test"].copy()

    names = [
        "Naif",
        "Naif_Dernier",
        "ARIMA",
        "SARIMA",
        "SARIMAX"
    ]

    predictions = []
    scores = []
    diagnostics = {}

    diagnostics["train"] = diagnostic_series(
        train["xle_return_log"]
    )

    # =====================================
    # 1. VALIDATION
    # =====================================

    for name in names:
        print("Validation :", name, flush=True)

        with warnings.catch_warnings():
            warnings.simplefilter("default")
            pred, fitted = predict_period(
                name, train, validation
            )

        score = metrics(
            validation["xle_return_log"], pred
        )

        scores.append({
            "periode": "validation",
            "modele": name,
            **score
        })

        for date, real, p in zip(
            validation["Date"],
            validation["xle_return_log"],
            pred
        ):
            predictions.append({
                "date_cible": date,
                "periode": "validation",
                "modele": name,
                "rendement_reel": real,
                "rendement_prevu": p
            })

        if fitted is not None:
            diagnostics[name] = diagnostic_residuals(
                fitted.resid
            )

    validation_scores = [
        s for s in scores
        if s["periode"] == "validation"
    ]

    selected = min(
        validation_scores,
        key=lambda row: (row["RMSE"], row["MAE"])
    )["modele"]

    print("Modèle choisi sur validation :", selected)

    # =====================================
    # 2. TEST
    # =====================================

    # Réentraînement sur train + validation.
    # Aucune donnée du test pour l'ajustement.
    history = df[
        df["split"].isin(["train", "validation"])
    ].copy()

    for name in names:
        print("Test :", name, flush=True)

        with warnings.catch_warnings():
            warnings.simplefilter("default")
            pred, _ = predict_period(
                name, history, test
            )

        score = metrics(
            test["xle_return_log"], pred
        )

        scores.append({
            "periode": "test",
            "modele": name,
            **score
        })

        for date, real, p in zip(
            test["Date"],
            test["xle_return_log"],
            pred
        ):
            predictions.append({
                "date_cible": date,
                "periode": "test",
                "modele": name,
                "rendement_reel": real,
                "rendement_prevu": p
            })

    # =====================================
    # 3. SAUVEGARDE DES RESULTATS
    # =====================================

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)

    scores_df = pd.DataFrame(scores)

    scores_df.to_csv(
        OUT / "D03_metrics.csv",
        index=False
    )

    pred_df = (
        pd.DataFrame(predictions)
        .sort_values(["date_cible", "modele"])
    )

    pred_df.to_csv(
        OUT / "D03_forecasts.csv",
        index=False,
        date_format="%Y-%m-%d"
    )

    (OUT / "D03_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2),
        encoding="utf-8"
    )

    # =====================================
    # 4. GRAPHIQUE DU MODELE SELECTIONNE
    # =====================================

    selected_test = pred_df[
        (pred_df["periode"] == "test")
        & (pred_df["modele"] == selected)
    ]

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        selected_test["date_cible"],
        selected_test["rendement_reel"],
        label="Rendement réel XLE",
        alpha=0.65
    )

    ax.plot(
        selected_test["date_cible"],
        selected_test["rendement_prevu"],
        label=f"Prévision {selected}",
        alpha=0.8
    )

    ax.set(
        title=f"D03 : test hors apprentissage — {selected}",
        xlabel="Date",
        ylabel="Rendement logarithmique"
    )

    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()

    fig.savefig(
        OUT / "figures/D03_previsions_test.png",
        dpi=160
    )

    plt.close(fig)

    # =====================================
    # 5. RAPPORT D03
    # =====================================

    lines = [
        "# D03 — Économétrie de la moyenne (XLE)",
        "",
        f"Exécution UTC : {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Protocole",
        "Cible : rendement logarithmique de XLE à une séance.",
        "Variable exogène SARIMAX : rendement SPY retardé d'une séance.",
        "Apprentissage : 2018–2022.",
        "Validation : 2023–2024.",
        "Test : 2025–2026-10-30.",
        "",
        "Prévisions one-step-ahead : chaque prévision utilise",
        "uniquement les informations disponibles avant la date cible.",
        "L'état est actualisé après observation du rendement réel.",
        "",
        "Modèles comparés : Naif, Naif_Dernier, ARIMA, SARIMA, SARIMAX.",
        "Choix du modèle par RMSE de validation uniquement.",
        "Réentraînement sur train+validation avant le test.",
        "Ordres des modèles économétriques fixés a priori.",
        "",
        "## Comparaison",
        "",
        scores_df.to_markdown(index=False)
        if _has_tabulate()
        else scores_df.to_string(index=False),
        "",
        f"**Modèle sélectionné sur validation : {selected}**",
        "",
        "## Diagnostics",
        "```json",
        json.dumps(diagnostics, indent=2),
        "```",
        "",
        "## Discussion",
        "- Comparer les performances au modèle Naif à rendement nul.",
        "- Vérifier la significativité des écarts de métriques.",
        "- Examiner l'autocorrélation des résidus.",
        "- Justifier l'hypothèse de saisonnalité de 5 séances.",
        "- Étudier la stabilité des performances dans le temps.",
        "- Les ordres proposés ne constituent pas une optimisation exhaustive.",
        "",
        "![Prévisions sur le test](figures/D03_previsions_test.png)"
    ]

    (OUT / "D03_comparison.md").write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("D03 terminé : reports/D03_comparison.md")


def _has_tabulate():
    try:
        import tabulate
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
