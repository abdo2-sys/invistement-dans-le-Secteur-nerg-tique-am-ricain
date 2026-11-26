
"""D05 - Comparaison commune D03 et D05."""

import numpy as np
import pandas as pd

from src.ml.evaluation import compute_metrics


EXPECTED_MODELS = [
    "Naif_zero",
    "Naif_dernier",
    "ARIMA",
    "SARIMA",
    "SARIMAX",
    "Ridge",
    "Decision_Tree",
    "Gradient_Boosting",
    "MLP"
]


def load_d03_predictions(path):

    df = pd.read_csv(path)

    df = df.rename(columns={
        "date": "Date",
        "periode": "split",
        "period": "split",
        "modele": "model",
        "y_true": "actual",
        "y_real": "actual",
        "return_real": "actual",
        "y_pred": "prediction",
        "forecast": "prediction",
        "prevision": "prediction"
    })

    required = [
        "Date",
        "split",
        "model",
        "actual",
        "prediction"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Colonnes D03 manquantes : {missing}. "
            f"Colonnes disponibles : {list(df.columns)}"
        )

    df["Date"] = pd.to_datetime(df["Date"])

    df["split"] = (
        df["split"].astype(str)
        .str.lower()
        .str.strip()
    )

    df["model"] = (
        df["model"].astype(str)
        .str.upper()
        .str.strip()
    )

    # Les baselines seront recalculees
    # directement dans le D05.

    df = df[
        df["model"].isin([
            "ARIMA",
            "SARIMA",
            "SARIMAX"
        ])
    ]

    return df[required].copy()


def align_predictions(predictions):

    df = predictions.copy()

    df["Date"] = pd.to_datetime(df["Date"])

    if df["Date"].isna().any():
        raise ValueError("Dates invalides.")

    if df.duplicated(
        ["Date", "split", "model"]
    ).any():

        raise ValueError(
            "Predictions dupliquees."
        )

    if not np.isfinite(
        df[["actual", "prediction"]]
        .to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Valeurs non finies."
        )

    aligned = []
    audit_rows = []

    for period in ["validation", "test"]:

        subset = df[
            df["split"] == period
        ].copy()

        available = set(subset["model"])

        missing = (
            set(EXPECTED_MODELS) - available
        )

        if missing:

            raise ValueError(
                f"{period} - modeles manquants : "
                f"{missing}"
            )

        subset = subset[
            subset["model"].isin(
                EXPECTED_MODELS
            )
        ]

        date_sets = [
            set(
                subset.loc[
                    subset["model"] == model,
                    "Date"
                ]
            )
            for model in EXPECTED_MODELS
        ]

        common_dates = set.intersection(
            *date_sets
        )

        if not common_dates:

            raise ValueError(
                f"Aucune date commune : {period}"
            )

        for model in EXPECTED_MODELS:

            model_dates = set(
                subset.loc[
                    subset["model"] == model,
                    "Date"
                ]
            )

            audit_rows.append({
                "split": period,
                "model": model,
                "initial_dates": len(model_dates),
                "common_dates": len(common_dates),
                "excluded_dates": len(
                    model_dates - common_dates
                )
            })

        subset = subset[
            subset["Date"].isin(common_dates)
        ]

        # Verification de la cible commune.

        actual_ranges = (
            subset.groupby("Date")["actual"]
            .agg(["min", "max"])
        )

        if not np.allclose(
            actual_ranges["min"],
            actual_ranges["max"],
            rtol=1e-8,
            atol=1e-10
        ):

            raise ValueError(
                f"Cibles incompatibles : {period}"
            )

        aligned.append(subset)

    return (
        pd.concat(
            aligned,
            ignore_index=True
        ).sort_values(
            ["split", "Date", "model"]
        ),
        pd.DataFrame(audit_rows)
    )


def build_global_comparison(predictions):

    rows = []

    for (period, model), subset in (
        predictions.groupby(
            ["split", "model"]
        )
    ):

        metrics = compute_metrics(
            subset["actual"],
            subset["prediction"]
        )

        rows.append({
            "split": period,
            "model": model,
            "observations": len(subset),
            **metrics
        })

    table = pd.DataFrame(rows)

    baseline = table[
        table["model"] == "Naif_zero"
    ][["split", "RMSE"]].rename(
        columns={
            "RMSE": "baseline_RMSE"
        }
    )

    table = table.merge(
        baseline,
        on="split",
        validate="many_to_one"
    )

    table["gain_vs_naive_pct"] = (
        100
        * (
            table["baseline_RMSE"]
            - table["RMSE"]
        )
        / table["baseline_RMSE"].replace(
            0, np.nan
        )
    )

    return table.sort_values(
        ["split", "RMSE", "MAE"]
    )
