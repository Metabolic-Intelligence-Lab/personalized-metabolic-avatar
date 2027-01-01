"""Single entry point for the three networks."""
from .recurrent import GRUNetwork, LSTMNetwork
from .transformer import TransformerNetwork

MODELS = {"gru": GRUNetwork, "lstm": LSTMNetwork, "transformer": TransformerNetwork}


class PMA:
    def __init__(self, model_type="gru", **kwargs):
        if model_type.lower() not in MODELS:
            raise ValueError("model_type must be 'gru', 'lstm' or 'transformer'.")
        self.model = MODELS[model_type.lower()](**kwargs)

    def upload_data(self, dataframe, n_test=14, scale_on="all"):
        self.model.upload(dataframe, n_test, scale_on)

    def initialize_model(self):
        self.model.initialize()

    def train_model(self):
        self.model.train()

    def tune_model(self, grid=None):
        return self.model.tuning(grid)

    def forecast(self):
        return self.model.forecast()

    def save_model(self, folder):
        self.model.save(folder)

    def load_model(self, folder):
        self.model.load(folder)
