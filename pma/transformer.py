"""Transformer encoder with a small dense head."""
import tensorflow as tf
from tensorflow.keras import layers

from .base import Forecaster


def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0):
    x = layers.LayerNormalization(epsilon=1e-6)(inputs)
    x = layers.MultiHeadAttention(key_dim=head_size, num_heads=num_heads, dropout=dropout)(x, x)
    x = layers.Dropout(dropout)(x)
    res = x + inputs
    x = layers.LayerNormalization(epsilon=1e-6)(res)
    x = layers.Conv1D(filters=ff_dim, kernel_size=1, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Conv1D(filters=inputs.shape[-1], kernel_size=1)(x)
    return x + res


class TransformerNetwork(Forecaster):
    HYPERPARAMETERS = ("head_size", "num_heads", "epochs", "batch_size", "dropout")
    DEFAULT_GRID = {"head_size": [64, 128, 256], "num_heads": [2, 4, 8],
                    "epochs": [50, 100, 150], "batch_size": [8, 16, 32], "dropout": [0.2]}

    def __init__(self, head_size=256, num_heads=4, **kwargs):
        super().__init__(**kwargs)
        self.head_size = head_size
        self.num_heads = num_heads

    def build(self):
        inputs = tf.keras.Input((self.n_days, self.n_features))
        x = inputs
        for _ in range(4):
            x = transformer_encoder(x, self.head_size, self.num_heads, 4, self.dropout)
        x = layers.GlobalAveragePooling1D(data_format="channels_first")(x)
        x = layers.Dense(128, activation="relu")(x)
        x = layers.Dropout(0.4)(x)
        model = tf.keras.Model(inputs, layers.Dense(1)(x))
        model.compile(loss="mae", optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4))
        return model
