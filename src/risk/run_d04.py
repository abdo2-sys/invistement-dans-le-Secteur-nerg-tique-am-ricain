
"""D04 - Module de risque.
Lancer : python -m scripts.run_d04
"""

from pathlib import Path
import json
import pandas as pd

from src.risk.arch_lm import test_arch_lm


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/processed/XLE_SPY_daily.csv"
OUT = ROOT / "reports"


def main():

    df = pd.read_csv(DATA, parse_dates=["Date"])
    df = df.sort_values("Date")

    # Utiliser uniquement les données d'apprentissage.
    train = df[df["split"] == "train"].copy()

    returns = train["xle_return_log"].dropna()

    # Résidus du modèle naïf à rendement nul.
    residuals = returns - 0.0

    # Test ARCH-LM.
    result = test_arch_lm(residuals, lags=10)

    print("\n===== D04 : TEST ARCH-LM =====")

    print("Nombre d'observations :", len(residuals))
    print("Statistique LM :", result["lm_statistic"])
    print("P-value :", result["lm_pvalue"])

    if result["arch_effect"]:
        print("H0 rejetée : présence d'effets ARCH.")
    else:
        print("H0 non rejetée : effets ARCH non démontrés.")

    # Sauvegarder les résultats.
    OUT.mkdir(parents=True, exist_ok=True)

    (OUT / "D04_arch_lm.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8"
    )

    print("\nRésultats sauvegardés :")
    print("reports/D04_arch_lm.json")


def plot_diagnostics(fitted, output):

    import numpy as np
    from scipy.stats import probplot
    from statsmodels.graphics.tsaplots import plot_acf

    z = np.asarray(fitted.std_resid, dtype=float)
    z = z[np.isfinite(z)]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # Résidus standardisés.
    axes[0, 0].plot(z, color="steelblue")
    axes[0, 0].axhline(0, color="black")
    axes[0, 0].set_title("Résidus standardisés")

    # Distribution des résidus.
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
        x, normal,
        color="darkorange",
        label="Loi normale"
    )

    axes[0, 1].set_title("Distribution des résidus")
    axes[0, 1].legend()

    # Autocorrélation des résidus au carré.
    plot_acf(
        z ** 2,
        lags=30,
        zero=False,
        ax=axes[1, 0]
    )

    axes[1, 0].set_title(
        "ACF des résidus standardisés au carré"
    )

    # QQ-Plot.
    probplot(z, dist="norm", plot=axes[1, 1])
    axes[1, 1].set_title("QQ-Plot - Normalité")

    fig.suptitle("XLE - Diagnostics GARCH(1,1)")

    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)

if __name__ == "__main__":
    main()
