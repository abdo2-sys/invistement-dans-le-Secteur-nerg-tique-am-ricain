
"""Graphiques de volatilité et diagnostics GARCH."""

import numpy as np
import matplotlib.pyplot as plt

from scipy.stats import probplot
from statsmodels.graphics.tsaplots import plot_acf


def plot_volatility(forecasts, output):

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(
        forecasts["Date"],
        forecasts["realized_volatility_proxy"] * 100,
        color="steelblue",
        alpha=0.45,
        label="Rendement absolu observé"
    )

    ax.plot(
        forecasts["Date"],
        forecasts["volatility_forecast"] * 100,
        color="darkorange",
        linewidth=1.5,
        label="Volatilité prévue GARCH"
    )

    ax.set_title(
        "XLE - Prévision de volatilité GARCH(1,1)"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Volatilité journalière (%)")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def plot_diagnostics(fitted, output):

    z = np.asarray(fitted.std_resid, dtype=float)
    z = z[np.isfinite(z)]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # 1. Résidus standardisés.
    axes[0, 0].plot(z, color="steelblue")
    axes[0, 0].axhline(0, color="black")
    axes[0, 0].set_title("Résidus standardisés")

    # 2. Distribution des résidus.
    axes[0, 1].hist(
        z,
        bins=40,
        density=True,
        color="steelblue",
        alpha=0.7
    )

    x = np.linspace(-5, 5, 200)

    normal = np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi)

    axes[0, 1].plot(
        x,
        normal,
        color="darkorange",
        label="Loi normale"
    )

    axes[0, 1].set_title("Distribution des résidus")
    axes[0, 1].legend()

    # 3. Autocorrélation des résidus au carré.
    plot_acf(
        z ** 2,
        lags=30,
        zero=False,
        ax=axes[1, 0]
    )

    axes[1, 0].set_title(
        "ACF des résidus standardisés au carré"
    )

    # 4. QQ-Plot.
    probplot(z, dist="norm", plot=axes[1, 1])

    axes[1, 1].set_title("QQ-Plot - Normalité")

    fig.suptitle("XLE - Diagnostics GARCH(1,1)")

    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)

def plot_var_es(risk, output, level=95):

    fig, ax = plt.subplots(figsize=(14, 6))

    # Pertes réellement observées.
    ax.plot(
        risk["Date"],
        risk["loss_real"] * 100,
        color="steelblue",
        alpha=0.6,
        label="Perte observée"
    )

    # Value at Risk.
    ax.plot(
        risk["Date"],
        risk[f"VaR_{level}"] * 100,
        color="darkorange",
        linewidth=1.5,
        label=f"VaR {level}%"
    )

    # Expected Shortfall.
    ax.plot(
        risk["Date"],
        risk[f"ES_{level}"] * 100,
        color="red",
        linewidth=1.5,
        linestyle="--",
        label=f"ES {level}%"
    )

    # Identifier les dépassements.
    violations = risk[
        risk[f"violation_{level}"] == 1
    ]

    ax.scatter(
        violations["Date"],
        violations["loss_real"] * 100,
        color="black",
        s=25,
        label="Dépassements VaR",
        zorder=5
    )

    ax.axhline(0, color="gray", linewidth=0.8)

    ax.set_title(
        f"XLE - VaR et ES journalières à {level}%"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Perte logarithmique (%)")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)

def plot_backtesting(table, output):

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, period in zip(
        axes, ["validation", "test"]
    ):

        subset = table[
            table["period"] == period
        ]

        x = np.arange(len(subset))
        width = 0.35

        ax.bar(
            x - width / 2,
            subset["expected_rate_pct"],
            width,
            color="steelblue",
            label="Taux théorique"
        )

        ax.bar(
            x + width / 2,
            subset["observed_rate_pct"],
            width,
            color="darkorange",
            label="Taux observé"
        )

        ax.set_xticks(x)

        ax.set_xticklabels([
            f"VaR {level}%"
            for level in subset["confidence"]
        ])

        ax.set_title(period.capitalize())
        ax.set_ylabel("Taux de dépassement (%)")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("XLE - Backtesting de la VaR")

    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)
