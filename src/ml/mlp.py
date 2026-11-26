
"""D05 - Multi-Layer Perceptron Regression."""

from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor


def build_mlp(
    hidden_layer_sizes=(32, 16),
    alpha=0.001,
    learning_rate_init=0.001,
    max_iter=500,
    random_state=42
):

    pipeline = Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "mlp",
            MLPRegressor(
                hidden_layer_sizes=hidden_layer_sizes,
                activation="relu",
                solver="adam",
                alpha=alpha,
                learning_rate_init=learning_rate_init,
                max_iter=max_iter,
                batch_size=32,
                early_stopping=False,
                shuffle=False,
                random_state=random_state
            )
        )
    ])

    model = TransformedTargetRegressor(
        regressor=pipeline,
        transformer=StandardScaler()
    )

    return model
