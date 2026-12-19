
"""
Member B: Risk / Ignition / Burn Probability Model.

Development version:
- Random Forest ignition classifier
- Synthetic training data (temporary)
- Terrain and weather vulnerability scoring
- Monte Carlo interface placeholder until FireSim is implemented
"""

from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier


GRID_SIZE = 64
RANDOM_SEED = 42

FEATURES = [
    "elevation",
    "slope",
    "aspect",
    "fuel_load",
    "fuel_type",
    "moisture",
    "wind_speed",
    "wind_alignment",
    "temp_c",
    "humidity_pct",
]

_model = None


def load_grid(path="data/processed/grid.npz") -> dict:
    """Load and validate the processed terrain grid."""

    with np.load(path) as data:
        grid = {key: data[key] for key in data.files}

    required = [
        "elevation", "slope", "aspect",
        "fuel_load", "fuel_type", "moisture"
    ]

    for key in required:
        if key not in grid:
            raise ValueError(f"Missing grid layer: {key}")

        if grid[key].shape != (GRID_SIZE, GRID_SIZE):
            raise ValueError(f"Invalid shape for {key}")

    return grid


def _weather_value(weather, key, default):
    """Read a weather value from a dictionary or pandas Series."""

    if hasattr(weather, "get"):
        value = weather.get(key, default)
    else:
        value = default

    if value is None or not np.isfinite(float(value)):
        return float(default)

    return float(value)


def _extract_features(grid, weather_row):
    """Convert terrain and weather into ML features."""

    shape = (GRID_SIZE, GRID_SIZE)

    required = [
        "elevation", "slope", "aspect",
        "fuel_load", "fuel_type", "moisture"
    ]

    for key in required:
        if key not in grid:
            raise ValueError(f"Missing feature: {key}")

        if np.asarray(grid[key]).shape != shape:
            raise ValueError(f"{key} must have shape {shape}")

    wind_speed = _weather_value(weather_row, "wind_speed", 5.0)
    wind_dir = _weather_value(weather_row, "wind_dir", 270.0)
    temp = _weather_value(weather_row, "temp_c", 30.0)
    humidity = _weather_value(weather_row, "humidity_pct", 30.0)

    # Wind direction is where wind blows FROM.
    # Fire is pushed in the opposite direction.
    wind_to = (wind_dir + 180.0) % 360.0

    aspect = np.asarray(grid["aspect"], dtype=np.float32)

    wind_alignment = (
        1.0 + np.cos(np.deg2rad(aspect - wind_to))
    ) / 2.0

    features = np.column_stack([
        np.asarray(grid["elevation"]).ravel(),
        np.asarray(grid["slope"]).ravel(),
        aspect.ravel(),
        np.asarray(grid["fuel_load"]).ravel(),
        np.asarray(grid["fuel_type"]).ravel(),
        np.asarray(grid["moisture"]).ravel(),
        np.full(GRID_SIZE**2, wind_speed),
        wind_alignment.ravel(),
        np.full(GRID_SIZE**2, temp),
        np.full(GRID_SIZE**2, humidity),
    ])

    if not np.all(np.isfinite(features)):
        raise ValueError("Features contain NaN or infinite values")

    return features.astype(np.float32)


def _make_synthetic_training_data(n_samples=12000):
    """
    Generate temporary synthetic training data.

    Labels are generated from a heuristic, not real wildfire observations.
    Replace this training process with real labelled data later.
    """

    rng = np.random.default_rng(RANDOM_SEED)

    elevation = rng.uniform(0, 2000, n_samples)
    slope = rng.uniform(0, 60, n_samples)
    aspect = rng.uniform(0, 360, n_samples)
    fuel_load = rng.uniform(0, 1, n_samples)
    fuel_type = rng.integers(1, 6, n_samples)
    moisture = rng.uniform(0, 1, n_samples)

    wind_speed = rng.uniform(0, 25, n_samples)
    wind_alignment = rng.uniform(0, 1, n_samples)
    temp = rng.uniform(0, 45, n_samples)
    humidity = rng.uniform(5, 100, n_samples)

    X = np.column_stack([
        elevation,
        slope,
        aspect,
        fuel_load,
        fuel_type,
        moisture,
        wind_speed,
        wind_alignment,
        temp,
        humidity,
    ])

    # Temporary heuristic used only to create synthetic labels.
    score = (
        1.8 * fuel_load
        + 1.4 * (1 - moisture)
        + 0.7 * wind_alignment * (wind_speed / 25)
        + 0.6 * (temp / 45)
        + 0.5 * (1 - humidity / 100)
        + 0.3 * (slope / 60)
        - 2.0
    )

    probability = 1 / (1 + np.exp(-score))
    y = rng.binomial(1, probability)

    return X.astype(np.float32), y


def train_model():
    """Train the temporary Random Forest baseline."""

    global _model

    X, y = _make_synthetic_training_data()

    _model = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )

    _model.fit(X, y)

    return _model


def ignition_prob(grid: dict, weather_row) -> np.ndarray:
    """
    Predict ignition probability for every cell.

    Returns:
        (64, 64) float32 probability map.
    """

    global _model

    if _model is None:
        train_model()

    X = _extract_features(grid, weather_row)

    probabilities = _model.predict_proba(X)[:, 1]

    return probabilities.reshape(
        GRID_SIZE, GRID_SIZE
    ).astype(np.float32)


def risk_prior(grid: dict) -> np.ndarray:
    """
    Calculate a terrain and vegetation vulnerability prior.

    This is a heuristic score, not a calibrated probability.
    """

    fuel = np.clip(grid["fuel_load"], 0, 1)
    moisture = np.clip(grid["moisture"], 0, 1)
    slope = np.clip(grid["slope"] / 60.0, 0, 1)

    score = (
        0.40 * fuel
        + 0.35 * (1 - moisture)
        + 0.25 * slope
    )

    return np.clip(score, 0, 1).astype(np.float32)


def save_model(path="results/ignition_model.joblib"):
    """Save the trained model."""

    import joblib

    if _model is None:
        train_model()

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(_model, path)


def load_model(path="results/ignition_model.joblib"):
    """Load a previously trained model."""

    import joblib

    global _model
    _model = joblib.load(path)

    return _model


def burn_probability(
    grid: dict,
    weather,
    ignition_cells,
    n_runs: int
) -> np.ndarray:
    """
    Temporary integration placeholder.

    The Lead's FireSim currently has no spread engine.
    This returns ignition-cell occupancy only.

    Replace with Monte Carlo FireSim integration after
    the Lead implements fire propagation.
    """

    result = np.zeros(
        (GRID_SIZE, GRID_SIZE),
        dtype=np.float32
    )

    for r, c in ignition_cells:
        if not (0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE):
            raise ValueError(f"Invalid ignition cell: {(r, c)}")

        result[r, c] = 1.0

    return result
