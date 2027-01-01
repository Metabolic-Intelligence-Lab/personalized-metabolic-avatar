# Differences from the lab's internal code

The networks come from the lab's internal repository (`Modelling/PMA`, November 2024). Layers, regularization, loss, optimizers, default hyperparameters, window length and train/test split are unchanged.

**Changed so that the code runs and is easier to read**

- Comments and messages translated into English; unused imports removed.
- Code repeated in the recurrent and Transformer classes moved to `pma/base.py`.
- Transformer: added missing imports and fixed the class name, which prevented it from loading.
- Random seed set before the weights are created, so that repeated runs on the same machine agree.
- Saving uses a folder with JSON, weights and scaler, instead of an Excel file and the older Keras format.
- `forecast()` returns a dictionary. The test days are no longer passed to training as validation data; they were only monitored, so results are not affected.
- Transformer tuning uses the same learning rate (1e-4) as normal training; the internal code used the Adam default during tuning only.
- The GPU-specific (`cudnn`) option was removed.

**Kept as it was, and worth knowing**

- The scaler is fitted on the whole series, test days included. Use `scale_on="train"` to fit it on the training days only.
- `tuning()` selects the model on the test days, so the error it returns is optimistic.

**New in this release**

- `simulation.py`, `synthetic.py`, the example and the tests.
