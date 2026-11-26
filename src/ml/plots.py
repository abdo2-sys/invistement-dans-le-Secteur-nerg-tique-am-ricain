
"""Graphiques des modeles Machine Learning."""

import matplotlib.pyplot as plt


def plot_predictions(results, model_name, output):

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(
        results["Date"],
        results["actual"] * 100,
        color="steelblue",
        alpha=0.6,
        label="Rendement observe"
    )

    ax.plot(
        results["Date"],
        results["prediction"] * 100,
        color="darkorange",
        linewidth=1.3,
        label=f"Prediction {model_name}"
    )

    ax.axhline(
        0,
        color="gray",
        linewidth=0.8
    )

    ax.set_title(
        f"XLE - Previsions {model_name}"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Rendement logarithmique (%)")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output, dpi=200)

    plt.close(fig)


def plot_coefficients(coefficients, output):

    coefficients = coefficients.sort_values(
        "coefficient"
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        coefficients["feature"],
        coefficients["coefficient"],
        color="steelblue"
    )

    ax.axvline(0, color="black")

    ax.set_title("Ridge - Coefficients standardises")
    ax.set_xlabel("Coefficient")
    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output, dpi=200)

    plt.close(fig)

def plot_feature_importance(
    importance,
    model_name,
    output
):

    importance = importance.sort_values(
        "importance"
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        importance["feature"],
        importance["importance"],
        color="steelblue"
    )

    ax.set_title(
        f"{model_name} - Importance des variables"
    )

    ax.set_xlabel("Importance relative")

    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output, dpi=200)

    plt.close(fig)


def plot_decision_tree(model, features, output):

    from sklearn.tree import plot_tree

    fig, ax = plt.subplots(figsize=(24, 12))

    plot_tree(
        model,
        feature_names=features,
        filled=True,
        rounded=True,
        fontsize=9,
        precision=6,
        ax=ax
    )

    ax.set_title(
        "XLE - Decision Tree Regression"
    )

    fig.tight_layout()
    fig.savefig(output, dpi=200)

    plt.close(fig)

def plot_boosting_learning_curve(
    learning_curve,
    output
):

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(
        learning_curve["iteration"],
        learning_curve["train_RMSE"],
        color="steelblue",
        label="Train"
    )

    ax.plot(
        learning_curve["iteration"],
        learning_curve["validation_RMSE"],
        color="darkorange",
        label="Validation"
    )

    ax.set_title(
        "Gradient Boosting - Courbe d'apprentissage"
    )

    ax.set_xlabel("Nombre d'arbres")
    ax.set_ylabel("RMSE")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output, dpi=200)

    plt.close(fig)

def plot_mlp_loss(loss_curve, output):

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(
        loss_curve["epoch"],
        loss_curve["training_loss"],
        color="steelblue",
        linewidth=1.5,
        label="Training loss"
    )

    ax.set_title(
        "MLP - Evolution de la fonction de perte"
    )

    ax.set_xlabel("Epoque")
    ax.set_ylabel("Loss - cible standardisee")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output, dpi=200)

    plt.close(fig)

def plot_tuning_results(results, output):

    fig, axes = plt.subplots(
        2, 2, figsize=(15, 10)
    )

    model_names = [
        "Ridge",
        "Decision_Tree",
        "Gradient_Boosting",
        "MLP"
    ]

    for ax, model_name in zip(
        axes.ravel(),
        model_names
    ):

        subset = results[
            results["model"] == model_name
        ].sort_values("configuration")

        colors = [
            "darkorange" if rank == 1
            else "steelblue"
            for rank in subset["rank"]
        ]

        ax.bar(
            subset["configuration"].astype(str),
            subset["RMSE"],
            color=colors
        )

        ax.set_title(model_name)
        ax.set_xlabel("Configuration")
        ax.set_ylabel("RMSE Validation")

        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "D05 - Recherche des hyperparametres"
    )

    fig.tight_layout()
    fig.savefig(output, dpi=200)

    plt.close(fig)


def plot_optimization_comparison(
    comparison,
    output
):

    fig, ax = plt.subplots(figsize=(12, 6))

    x = list(range(len(comparison)))
    width = 0.35

    ax.bar(
        [i - width / 2 for i in x],
        comparison["initial_RMSE"],
        width,
        color="steelblue",
        label="Configuration initiale"
    )

    ax.bar(
        [i + width / 2 for i in x],
        comparison["optimized_RMSE"],
        width,
        color="darkorange",
        label="Configuration optimisee"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        comparison["model"],
        rotation=15
    )

    ax.set_title(
        "D05 - Avant et apres optimisation"
    )

    ax.set_ylabel("RMSE Validation")

    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output, dpi=200)

    plt.close(fig)

def plot_global_comparison(table, output):

    fig, axes = plt.subplots(
        1, 2, figsize=(17, 7)
    )

    for ax, period in zip(
        axes,
        ["validation", "test"]
    ):

        subset = table[
            table["split"] == period
        ].sort_values("RMSE")

        ax.barh(
            subset["model"],
            subset["RMSE"],
            color="steelblue"
        )

        ax.invert_yaxis()

        ax.set_title(period.upper())
        ax.set_xlabel("RMSE")

        ax.grid(axis="x", alpha=0.3)

    fig.suptitle(
        "Comparaison globale D03 / D05"
    )

    fig.tight_layout()
    fig.savefig(output, dpi=200)

    plt.close(fig)


def plot_regime_comparison(table, output):

    subset = table[
        table["split"] == "test"
    ]

    pivot = subset.pivot(
        index="model",
        columns="regime",
        values="RMSE"
    )

    pivot = pivot.reindex(
        columns=["Faible", "Modere", "Fort"]
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(15, 7),
        color=[
            "seagreen",
            "darkorange",
            "firebrick"
        ]
    )

    ax.set_title(
        "RMSE par regime de volatilite - Test"
    )

    ax.set_ylabel("RMSE")
    ax.set_xlabel("Modele")

    ax.grid(axis="y", alpha=0.3)

    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(output, dpi=200)

    plt.close()


def plot_degradation(table, output):

    subset = table[
        table["split"] == "test"
    ].dropna(
        subset=["degradation_pct"]
    ).sort_values(
        "degradation_pct"
    )

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    ax.barh(
        subset["model"],
        subset["degradation_pct"],
        color="darkorange"
    )

    ax.axvline(0, color="black")

    ax.set_title(
        "Degradation en regime de forte volatilite"
    )

    ax.set_xlabel(
        "Variation relative du RMSE (%)"
    )

    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output, dpi=200)

    plt.close(fig)
