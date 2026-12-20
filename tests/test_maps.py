import numpy as np
from src import model


def test_burn_probability_is_real_monte_carlo():
    import pandas as pd
    g = model.load_grid(); w = pd.read_csv("data/processed/weather.csv")
    bp = model.burn_probability(g, w, [(32, 32)], 8)
    assert bp.shape == (64, 64) and bp.dtype == np.float32 and 0 <= bp.min() and bp.max() <= 1
    assert bp[32, 32] == 1.0                      # ignition cell always burns
    assert (bp > 0).sum() > 1                     # fire spreads beyond the ignition cell (not a placeholder)


def test_saved_maps_follow_the_contract():
    for f in ("risk_prior", "burn_probability"):
        a = np.load(f"data/processed/{f}.npy")
        assert a.shape == (64, 64) and a.dtype == np.float32 and a.min() >= 0 and a.max() <= 1
