
"""Tests for the Fireline simulation pipeline."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.simulate import FireSim


ROOT = Path(__file__).resolve().parent.parent

GRID_PATH = ROOT / "data" / "processed" / "grid.npz"
WEATHER_PATH = ROOT / "data" / "processed" / "weather.csv"


def load_processed_data():
    """Load preprocessed terrain and weather datasets."""

    if not GRID_PATH.exists():
        raise FileNotFoundError(
            "Processed grid not found. Run python src/preprocess.py first."
        )

    if not WEATHER_PATH.exists():
        raise FileNotFoundError(
            "Processed weather not found. Run python src/preprocess.py first."
        )

    with np.load(GRID_PATH) as data:
        grid = {key: data[key].copy() for key in data.files}

    weather = pd.read_csv(WEATHER_PATH)

    return grid, weather


def _sim():
    """Create a simulation using processed CSV data."""

    cfg = load_config()
    sim = FireSim(cfg)

    grid, weather = load_processed_data()

    sim.reset(
        grid,
        weather,
        [(32, 32)],
        seed=0
    )

    return sim


def test_simulation_runs():

    sim = _sim()

    state = sim.step([])

    assert state["fire_state"].shape == (64, 64)


def test_simulation_uses_valid_grid():

    grid, weather = load_processed_data()

    assert len(grid) == 7
    assert grid["elevation"].shape == (64, 64)
    assert grid["fuel_type"].dtype == np.int32

    assert not weather.empty
    assert len(weather.columns) == 5
