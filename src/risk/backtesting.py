
"""Backtesting des prévisions de volatilité, VaR et ES."""

import numpy as np
import pandas as pd

from scipy.stats import chi2, binomtest
from scipy.special import xlogy


def volatility_metrics(forecasts):

    actual = forecasts["realized_variance_proxy"].to_numpy()
    predicted = forecasts["variance_forecast"].to_numpy()

    if len(actual) == 0:
        raise ValueError("Echantillon vide.")

    if not np.isfinite(actual).all():
        raise ValueError("Variances observées invalides.")

    if not np.isfinite(predicted).all() or (predicted <= 0).any():
        raise ValueError("Variances prévues invalides.")

    errors = actual - predicted

    return {
        "observations": len(actual),
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "QLIKE": float(
            np.mean(np.log(predicted) + actual / predicted)
        )
    }


def log_likelihood(k, n, p):

    return float(
        xlogy(k, p)
        + xlogy(n - k, 1 - p)
    )


def kupiec_test(violations, alpha):

    v = np.asarray(violations, dtype=int)

    n = len(v)
    k = int(v.sum())

    observed_rate = k / n

    ll_null = log_likelihood(k, n, alpha)

    ll_alt = log_likelihood(
        k, n, observed_rate
    )

    lr = max(0.0, 2 * (ll_alt - ll_null))

    return lr, float(chi2.sf(lr, df=1))


def christoffersen_test(violations):

    v = np.asarray(violations, dtype=int)

    previous = v[:-1]
    current = v[1:]

    n00 = int(np.sum((previous == 0) & (current == 0)))
    n01 = int(np.sum((previous == 0) & (current == 1)))
    n10 = int(np.sum((previous == 1) & (current == 0)))
    n11 = int(np.sum((previous == 1) & (current == 1)))

    # Test non informatif si un état est absent.
    if n00 + n01 == 0 or n10 + n11 == 0:
        return np.nan, np.nan

    p01 = n01 / (n00 + n01)
    p11 = n11 / (n10 + n11)

    p = (n01 + n11) / (len(v) - 1)

    ll_null = log_likelihood(
        n01 + n11,
        len(v) - 1,
        p
    )

    ll_alt = (
        log_likelihood(n01, n00 + n01, p01)
        + log_likelihood(n11, n10 + n11, p11)
    )

    lr = max(0.0, 2 * (ll_alt - ll_null))

    return lr, float(chi2.sf(lr, df=1))


def risk_backtesting(risk, level=95):

    risk = risk.sort_values("Date")

    alpha = 1 - level / 100

    violations = risk[f"violation_{level}"].to_numpy()

    n = len(violations)

    if n < 2:
        raise ValueError("Echantillon insuffisant.")

    k = int(violations.sum())

    lr_uc, p_uc = kupiec_test(
        violations, alpha
    )

    lr_ind, p_ind = christoffersen_test(
        violations
    )

    # Couverture conditionnelle.
    lr_cc = lr_uc + lr_ind
    p_cc = float(chi2.sf(lr_cc, df=2))

    # Test binomial exact.
    p_exact = binomtest(
        k, n, alpha
    ).pvalue

    # Vérification descriptive de l'ES.
    exceeded = risk[
        risk[f"violation_{level}"] == 1
    ]

    if len(exceeded) > 0:

        mean_loss = float(
            exceeded["loss_real"].mean()
        )

        mean_es = float(
            exceeded[f"ES_{level}"].mean()
        )

        es_gap = mean_loss - mean_es

    else:

        mean_loss = np.nan
        mean_es = np.nan
        es_gap = np.nan

    # Moment de calibration ES/VaR.
    es_calibration = (
        risk[f"VaR_{level}"]
        + np.maximum(
            risk["loss_real"] - risk[f"VaR_{level}"],
            0
        ) / alpha
        - risk[f"ES_{level}"]
    ).mean()

    return {
        "confidence": level,
        "observations": n,
        "expected_violations": n * alpha,
        "observed_violations": k,
        "expected_rate_pct": alpha * 100,
        "observed_rate_pct": k / n * 100,

        "kupiec_pvalue": p_uc,
        "christoffersen_pvalue": p_ind,
        "conditional_coverage_pvalue": p_cc,
        "binomial_exact_pvalue": float(p_exact),

        "mean_var_pct": float(
            risk[f"VaR_{level}"].mean() * 100
        ),

        "mean_es_pct": float(
            risk[f"ES_{level}"].mean() * 100
        ),

        "mean_exceeded_loss_pct": mean_loss * 100,
        "mean_es_on_violations_pct": mean_es * 100,
        "es_gap_pct": es_gap * 100,
        "es_calibration_pct": float(es_calibration * 100)
    }


def build_backtesting_tables(risk):

    volatility_rows = []
    risk_rows = []

    for period in ["validation", "test"]:

        subset = risk[
            risk["split"] == period
        ].copy()

        volatility_rows.append({
            "period": period,
            **volatility_metrics(subset)
        })

        for level in [95, 99]:

            risk_rows.append({
                "period": period,
                **risk_backtesting(subset, level)
            })

    return (
        pd.DataFrame(volatility_rows),
        pd.DataFrame(risk_rows)
    )
