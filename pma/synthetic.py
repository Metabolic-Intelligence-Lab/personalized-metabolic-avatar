"""Simulated self-monitoring diary. No real person is represented."""
import numpy as np
import pandas as pd

from .data import COLUMNS


def make_synthetic_subject(n_days=330, start_weight=75.0, expenditure=2300.0, seed=0):
    """Daily weight, energy balance (kcal) and macronutrients (g) of an invented person.

    Tissue mass follows the cumulative energy balance (7700 kcal per kg); scale
    readings add a carbohydrate-dependent water shift and random noise. The
    parameters are illustrative and were not fitted to the study data.
    """
    rng = np.random.default_rng(seed)
    days = np.arange(n_days)
    balance = (250 * np.sin(2 * np.pi * days / 120)
               + 250 * np.isin(days % 7, (5, 6)) - 70 + rng.normal(0, 300, n_days))
    intake = expenditure + balance
    shares = rng.dirichlet((50, 20, 30), n_days)
    carbs, proteins, lipids = (shares * intake[:, None] / np.array([3.75, 4.0, 9.0])).T
    mass = start_weight + np.r_[0, np.cumsum(balance)[:-1]] / 7700
    water = 0.004 * (np.r_[carbs.mean(), carbs[:-1]] - carbs.mean())
    weight = mass + water + rng.normal(0, 0.2, n_days)
    return pd.DataFrame(
        np.column_stack([weight, balance, carbs, proteins, lipids]), columns=COLUMNS
    ).round({"weight": 2, "energy_balance": 0, "carbohydrates": 1, "proteins": 1, "lipids": 1})
