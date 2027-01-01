import numpy as np
import pytest

from pma import PMA, make_synthetic_subject
from pma.data import COLUMNS
from pma.simulation import constant_plan, simulate

SMALL = {
    "gru": dict(units=8, epochs=2),
    "lstm": dict(units=8, epochs=2),
    "transformer": dict(head_size=8, num_heads=2, epochs=2),
}


def fitted(kind="gru", **kw):
    avatar = PMA(kind, **SMALL[kind])
    avatar.upload_data(make_synthetic_subject(80), **kw)
    avatar.initialize_model()
    avatar.train_model()
    return avatar


def test_windows_are_aligned():
    diary = make_synthetic_subject(80)
    avatar = PMA("gru")
    avatar.upload_data(diary)
    net = avatar.model
    assert net.train_X.shape == (66, 7, 5) and net.test_X.shape == (7, 7, 5)
    np.testing.assert_allclose(net.to_weight(net.test_y), diary["weight"].values[-7:], atol=1e-3)
    first = net.scaler.inverse_transform(net.train_X[0])
    np.testing.assert_allclose(first, diary[COLUMNS].values[:7], atol=1e-2)


def test_scaler_can_ignore_the_test_days():
    diary = make_synthetic_subject(80)
    diary.loc[79, "weight"] = 200
    avatar = PMA("gru")
    avatar.upload_data(diary, scale_on="train")
    assert avatar.model.scaler.data_max_[0] < 100


@pytest.mark.parametrize("kind", SMALL)
def test_train_forecast_save_load(kind, tmp_path):
    avatar = fitted(kind)
    result = avatar.forecast()
    assert len(result["prediction"]) == 7 and np.isfinite(result["rmse"])
    avatar.save_model(tmp_path / "m")
    other = PMA(kind)
    other.load_model(tmp_path / "m")
    other.upload_data(make_synthetic_subject(80))
    np.testing.assert_allclose(other.forecast()["prediction"], result["prediction"], rtol=1e-5)


def test_training_is_repeatable():
    a, b = fitted().forecast(), fitted().forecast()
    np.testing.assert_allclose(a["prediction"], b["prediction"], rtol=1e-5)


def test_tuning_keeps_the_best_model():
    avatar = PMA("gru", epochs=1)
    avatar.upload_data(make_synthetic_subject(80))
    rmse, params = avatar.tune_model({"units": [4, 8], "epochs": [1], "batch_size": [16]})
    assert params["units"] in (4, 8)
    assert avatar.forecast()["rmse"] == pytest.approx(rmse)


def test_simulation_starts_from_the_same_weight():
    avatar, diary = fitted(), make_synthetic_subject(80)
    low = simulate(avatar, diary, constant_plan(-500, 2300))
    high = simulate(avatar, diary, constant_plan(500, 2300))
    assert len(low) == 8 and low[0] == pytest.approx(high[0])
