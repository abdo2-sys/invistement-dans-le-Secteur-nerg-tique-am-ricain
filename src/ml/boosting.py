
"""D05 - Gradient Boosting Regression."""

from sklearn.ensemble import GradientBoostingRegressor


def build_boosting(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=2,
    min_samples_leaf=10,
    random_state=42
):

    model = GradientBoostingRegressor(
        loss="squared_error",
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state
    )

    return model
