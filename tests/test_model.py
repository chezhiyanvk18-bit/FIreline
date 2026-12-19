
import numpy as np

from src.model import train_model, ignition_prob, risk_prior


def make_test_grid():
    rng = np.random.default_rng(42)

    return {
        "elevation": rng.uniform(0, 2000, (64, 64)),
        "slope": rng.uniform(0, 60, (64, 64)),
        "aspect": rng.uniform(0, 360, (64, 64)),
        "fuel_load": rng.uniform(0, 1, (64, 64)),
        "fuel_type": rng.integers(1, 6, (64, 64)),
        "moisture": rng.uniform(0, 1, (64, 64)),
    }


def test_model_training():
    assert train_model() is not None


def test_ignition_probability():
    result = ignition_prob(
        make_test_grid(),
        {
            "wind_speed": 5,
            "wind_dir": 270,
            "temp_c": 30,
            "humidity_pct": 30,
        },
    )

    assert result.shape == (64, 64)
    assert result.dtype == np.float32
    assert np.all((result >= 0) & (result <= 1))


def test_risk_prior():
    result = risk_prior(make_test_grid())

    assert result.shape == (64, 64)
    assert result.dtype == np.float32
    assert np.all((result >= 0) & (result <= 1))
