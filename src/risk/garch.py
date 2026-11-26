
"""Estimation du modèle GARCH(1,1)."""

import numpy as np
from arch import arch_model


def fit_garch(residuals):

    # Conversion des rendements décimaux en pourcentages.
    residuals_pct = np.asarray(
        residuals, dtype=float
    ) * 100

    # Configuration GARCH(1,1).
    model = arch_model(
        residuals_pct,
        mean="Zero",
        vol="GARCH",
        p=1,
        q=1,
        dist="normal",
        rescale=False
    )

    # Estimation des paramètres.
    fitted = model.fit(disp="off")

    return fitted


def garch_parameters(fitted):

    omega = float(fitted.params["omega"])
    alpha = float(fitted.params["alpha[1]"])
    beta = float(fitted.params["beta[1]"])

    return {
        "omega": omega,
        "alpha": alpha,
        "beta": beta,
        "persistence": alpha + beta,
        "stationary_variance": bool(alpha + beta < 1),
        "converged": bool(fitted.convergence_flag == 0),
        "log_likelihood": float(fitted.loglikelihood),
        "AIC": float(fitted.aic),
        "BIC": float(fitted.bic)
    }
