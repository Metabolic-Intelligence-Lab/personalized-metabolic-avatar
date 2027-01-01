"""Steps shared by the recurrent networks and the Transformer."""
import json
from itertools import product
from math import sqrt
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_squared_error

from .data import dataframe_to_reframe, split_reframed

SEED = 1337


class Forecaster:
    """Upload data, build, train, forecast. Subclasses define build() and HYPERPARAMETERS."""

    HYPERPARAMETERS = ()
    DEFAULT_GRID = {}

    def __init__(self, epochs=100, batch_size=16, dropout=0.2, activation="relu", n_days=7):
        self.epochs = epochs
        self.batch_size = batch_size
        self.dropout = dropout
        self.activation = activation
        self.n_days = n_days
        self.model = None

    def build(self):
        raise NotImplementedError

    def upload(self, dataframe, n_test=14, scale_on="all"):
        """Prepare the data.

        n_test: days kept out of training. The first n_days of them are
        consumed by the input window, so n_test - n_days days are forecast
        (7 with the defaults).
        scale_on: "all" fits the min-max scaler on the whole series (lab code);
        "train" fits it on the training days only.
        """
        if scale_on not in ("all", "train"):
            raise ValueError("scale_on must be 'all' or 'train'.")
        if n_test <= self.n_days:
            raise ValueError("n_test must be larger than n_days.")
        if dataframe.isna().any().any():
            raise ValueError("The data contain missing values: fill them first.")
        self.df = dataframe
        self.n_train = len(dataframe) - n_test
        if self.n_train < 1:
            raise ValueError("Not enough days to train.")
        # The last training target is day n_train + n_days - 1.
        n_fit = None if scale_on == "all" else self.n_train + self.n_days
        self.scaler, self.n_features, self.reframed = dataframe_to_reframe(
            dataframe, self.n_days, n_fit
        )
        self.train_X, self.train_y, self.test_X, self.test_y = split_reframed(
            self.reframed, self.n_train, self.n_days, self.n_features
        )

    def initialize(self):
        tf.keras.utils.set_random_seed(SEED)
        self.model = self.build()

    def train(self):
        if self.model is None:
            raise RuntimeError("Call initialize_model() before train_model().")
        self.history = self.model.fit(
            self.train_X, self.train_y, epochs=self.epochs, batch_size=self.batch_size,
            verbose=0, shuffle=False,
        )

    def to_weight(self, scaled):
        """Convert scaled model outputs back to kilograms."""
        padded = np.zeros((len(scaled), self.n_features))
        padded[:, 0] = np.ravel(scaled)
        return self.scaler.inverse_transform(padded)[:, 0]

    def forecast(self):
        """One-day-ahead forecast of the test days: dict with rmse, prediction, actual."""
        prediction = self.to_weight(self.model.predict(self.test_X, verbose=0))
        actual = self.to_weight(self.test_y)
        return {
            "rmse": sqrt(mean_squared_error(actual, prediction)),
            "prediction": prediction,
            "actual": actual,
        }

    def tuning(self, grid=None):
        """Grid search, keeping the model with the lowest RMSE on the test days.

        As in the lab code, the RMSE returned here is also the selection
        criterion, so it is optimistic: judge the chosen model on other days.
        """
        grid = {**{k: [getattr(self, k)] for k in self.HYPERPARAMETERS},
                **(self.DEFAULT_GRID if grid is None else grid)}
        best = None
        for combination in product(*grid.values()):
            params = dict(zip(grid, combination))
            self.update_parameters(params)
            self.initialize()
            self.train()
            rmse = self.forecast()["rmse"]
            if best is None or rmse < best[0]:
                best = (rmse, params, self.model)
        rmse, params, self.model = best
        self.update_parameters(params)
        return rmse, params

    def get_parameters(self):
        return {k: getattr(self, k) for k in self.HYPERPARAMETERS}

    def update_parameters(self, params):
        for name, value in params.items():
            if name not in self.HYPERPARAMETERS:
                raise ValueError(f"Unknown hyperparameter: {name}")
            setattr(self, name, value)

    def save(self, folder):
        """Save weights, hyperparameters and scaler. They derive from personal data."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        config = {**self.get_parameters(), "activation": self.activation,
                  "n_days": self.n_days, "n_features": self.n_features}
        (folder / "config.json").write_text(json.dumps(config, indent=2))
        self.model.save_weights(folder / "model.weights.h5")
        joblib.dump(self.scaler, folder / "scaler.joblib")

    def load(self, folder):
        """Load a folder written by save(). Only open folders you trust (joblib)."""
        folder = Path(folder)
        for name, value in json.loads((folder / "config.json").read_text()).items():
            setattr(self, name, value)
        self.initialize()
        self.model.load_weights(folder / "model.weights.h5")
        self.scaler = joblib.load(folder / "scaler.joblib")
