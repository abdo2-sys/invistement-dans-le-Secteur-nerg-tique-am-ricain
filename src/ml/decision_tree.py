
"""D05 - Decision Tree Regression."""

from sklearn.tree import DecisionTreeRegressor


def build_decision_tree(
    max_depth=3,
    min_samples_leaf=10,
    random_state=42
):

    model = DecisionTreeRegressor(
        criterion="squared_error",
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state
    )

    return model
