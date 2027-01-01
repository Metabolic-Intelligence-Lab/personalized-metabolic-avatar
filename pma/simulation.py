"""What-if simulation: the network is fed its own forecasts, day after day.

Written for this release from the description of walk-forward simulation in
Abeltino et al. 2022. It is not the script used for the paper.
"""
import numpy as np
import pandas as pd

from .data import COLUMNS

#: kcal per gram, as in the paper's thermic-effect formula
KCAL_PER_G = {"carbohydrates": 3.75, "proteins": 4.0, "lipids": 9.0}
#: share of energy used in the paper's simulated diets
SHARES = {"carbohydrates": 0.50, "proteins": 0.20, "lipids": 0.30}


def constant_plan(energy_balance, expenditure, n_days=7):
    """Diet plan with a fixed daily energy balance (kcal) and a 50/20/30 split."""
    intake = expenditure + energy_balance
    if intake <= 0:
        raise ValueError("Energy intake must be positive.")
    row = {"energy_balance": energy_balance}
    row.update({k: SHARES[k] * intake / KCAL_PER_G[k] for k in SHARES})
    return pd.DataFrame([row] * n_days)[COLUMNS[1:]]


def simulate(avatar, history, plan):
    """Forecast weight under a plan.

    Returns len(plan) + 1 weights: the first is the forecast for the first
    day of the plan, which depends on the history only; the last is the
    morning after the plan ends.
    """
    net = avatar.model
    window = history[COLUMNS].values[-net.n_days:].astype("float32")
    weights = []
    for day in range(len(plan) + 1):
        x = net.scaler.transform(window)[None, ...].astype("float32")
        weights.append(float(net.to_weight(net.model.predict(x, verbose=0))[0]))
        if day < len(plan):
            row = np.r_[weights[-1], plan[COLUMNS[1:]].values[day]]
            window = np.vstack([window[1:], row]).astype("float32")
    return np.array(weights)
