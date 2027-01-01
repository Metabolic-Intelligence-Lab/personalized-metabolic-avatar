"""Turn a daily table into supervised windows (lab code, comments translated)."""
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

#: Column order expected by the models. Body weight must come first.
COLUMNS = ["weight", "energy_balance", "carbohydrates", "proteins", "lipids"]


def series_to_supervised(data, n_in=1, dropnan=True):
    """Return lagged inputs (t-n_in ... t-1) next to the values at time t."""
    df = pd.DataFrame(data)
    n_vars = df.shape[1]
    cols, names = [], []
    for i in range(n_in, 0, -1):
        cols.append(df.shift(i))
        names += [f"var{j + 1}(t-{i})" for j in range(n_vars)]
    cols.append(df)
    names += [f"var{j + 1}(t)" for j in range(n_vars)]
    out = pd.concat(cols, axis=1)
    out.columns = names
    return out.dropna() if dropnan else out


def dataframe_to_reframe(dataframe, n_days, n_fit=None):
    """Scale to [0, 1] and build windows; only weight at time t is kept as the target.

    n_fit: number of initial days used to fit the scaler. None uses every day,
    as in the lab code.
    """
    values = dataframe.values.astype("float32")
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(values if n_fit is None else values[:n_fit])
    n_features = dataframe.shape[1]
    reframed = series_to_supervised(scaler.transform(values), n_days)
    if n_features > 1:
        reframed = reframed.iloc[:, : -(n_features - 1)]
    return scaler, n_features, reframed


def split_reframed(reframed, n_train, n_days, n_features):
    """First n_train windows for training, the rest for testing."""
    values = reframed.values
    n_obs = n_features * n_days
    train, test = values[:n_train], values[n_train:]
    return (
        train[:, :n_obs].reshape((-1, n_days, n_features)),
        train[:, -1],
        test[:, :n_obs].reshape((-1, n_days, n_features)),
        test[:, -1],
    )
