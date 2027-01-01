"""Single-layer GRU and LSTM networks."""
from tensorflow.keras import Input, Sequential, regularizers
from tensorflow.keras.layers import GRU, LSTM, Dense, Dropout

from .base import Forecaster


class RecurrentNetwork(Forecaster):
    HYPERPARAMETERS = ("units", "epochs", "batch_size", "dropout")
    DEFAULT_GRID = {"units": [50, 100, 150], "epochs": [50, 100, 150],
                    "batch_size": [8, 16, 32], "dropout": [0.2]}
    layer_class = None

    def __init__(self, units=100, **kwargs):
        super().__init__(**kwargs)
        self.units = units

    def build(self):
        model = Sequential([
            Input((self.n_days, self.n_features)),
            self.layer_class(
                self.units, activation=self.activation,
                kernel_regularizer=regularizers.L1L2(l1=1e-5, l2=1e-4),
                bias_regularizer=regularizers.L2(1e-4),
                activity_regularizer=regularizers.L2(1e-5),
            ),
            Dropout(self.dropout),
            Dense(1),
        ])
        model.compile(loss="mae", optimizer="adam")
        return model


class GRUNetwork(RecurrentNetwork):
    layer_class = GRU


class LSTMNetwork(RecurrentNetwork):
    layer_class = LSTM
