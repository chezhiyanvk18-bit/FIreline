
"""
Member B: Risk / Ignition / Burn Probability Model.

Development version:
- Random Forest ignition classifier
- Synthetic training data (temporary)
- Terrain and weather vulnerability scoring
- Monte Carlo interface placeholder until FireSim is implemented

IMPORTANT:
Synthetic training labels are not real wildfire observations.
The burn_probability function does not yet simulate fire propagation.
"""

from pathlib import Path

import numpy as np
import yaml
from sklearn.ensemble import RandomForestClassifier


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "configs" / "config.yaml"

with CONFIG_PATH.open("r", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)

GRID_SIZE = int(CONFIG["grid"]["size"])

MODEL_CONFIG = CONFIG["model"]
TRAINING_CONFIG = MODEL_CONFIG["training"]
RISK_CONFIG = MODEL_CONFIG["risk_prior"]

RANDOM_SEED = int(MODEL_CONFIG["random_seed"])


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


# ============================================================
# 2. LOAD AND VALIDATE TERRAIN GRID
# ============================================================

def load_grid(path=None) -> dict:
    """Load and validate the seven processed terrain grid layers."""

    if path is None:
        path = BASE_DIR / CONFIG["paths"]["grid"]
    else:
        path = Path(path)

        if not path.is_absolute():
            path = BASE_DIR / path

    if not path.exists():
        raise FileNotFoundError(f"Grid file not found: {path}")

    with np.load(path) as data:
        grid = {key: data[key] for key in data.files}

    required = [
        "elevation",
        "slope",
        "aspect",
        "fuel_load",
        "fuel_type",
        "moisture",
        "risk_prior",
    ]

    expected_shape = (GRID_SIZE, GRID_SIZE)

    for key in required:

        if key not in grid:
            raise ValueError(f"Missing grid layer: {key}")

        if grid[key].shape != expected_shape:
            raise ValueError(f"Invalid shape for {key}")

        if not np.all(np.isfinite(grid[key])):
            raise ValueError(f"Non-finite values in {key}")

        expected_dtype = (
            np.int32 if key == "fuel_type" else np.float32
        )

        if grid[key].dtype != expected_dtype:
            raise ValueError(
                f"Invalid dtype for {key}: "
                f"expected {expected_dtype}, got {grid[key].dtype}"
            )

    return grid


# ============================================================
# 3. WEATHER VALUE HELPER
# ============================================================

def _weather_value(weather, key, default):
    """Read a weather value from a dictionary or pandas Series."""

    if hasattr(weather, "get"):
        value = weather.get(key, default)
    else:
        value = default

    try:
        value = float(value)
    except (TypeError, ValueError):
        return float(default)

    if not np.isfinite(value):
        return float(default)

    return value


# ============================================================
# 4. FEATURE EXTRACTION
# ============================================================

def _extract_features(grid, weather_row):
    """Convert terrain and weather into ML features."""

    shape = (GRID_SIZE, GRID_SIZE)

    required = [
        "elevation",
        "slope",
        "aspect",
        "fuel_load",
        "fuel_type",
        "moisture",
    ]

    # Validate required terrain layers.
    for key in required:

        if key not in grid:
            raise ValueError(f"Missing feature: {key}")

        if np.asarray(grid[key]).shape != shape:
            raise ValueError(f"{key} must have shape {shape}")

        if not np.all(np.isfinite(grid[key])):
            raise ValueError(f"Non-finite values in {key}")

    # Read weather values.
    wind_speed = _weather_value(
        weather_row, "wind_speed", 5.0
    )

    wind_dir = _weather_value(
        weather_row, "wind_dir", 270.0
    )

    temp = _weather_value(
        weather_row, "temp_c", 30.0
    )

    humidity = _weather_value(
        weather_row, "humidity_pct", 30.0
    )

    # Wind direction indicates where wind blows FROM.
    # Fire is pushed in the opposite direction.
    wind_to = (wind_dir + 180.0) % 360.0

    # Aspect indicates the downhill direction.
    aspect = np.asarray(
        grid["aspect"], dtype=np.float32
    )

    # Calculate the uphill direction.
    uphill_direction = (aspect + 180.0) % 360.0

    # Calculate wind alignment with the uphill direction.
    # 1.0 = directly uphill
    # 0.5 = perpendicular
    # 0.0 = directly downhill
    wind_alignment = (
        1.0 + np.cos(
            np.deg2rad(uphill_direction - wind_to)
        )
    ) / 2.0

    # Construct the machine-learning feature matrix.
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

    # Reject invalid feature values.
    if not np.all(np.isfinite(features)):
        raise ValueError(
            "Features contain NaN or infinite values"
        )

    return features.astype(np.float32)


# ============================================================
# 5. SYNTHETIC TRAINING DATA
# ============================================================

def _make_synthetic_training_data(n_samples=None):
    """
    Generate temporary synthetic training data.

    Labels are generated from a heuristic, not real wildfire
    observations. Replace this process with real labelled data
    when suitable data becomes available.
    """

    if n_samples is None:
        n_samples = int(TRAINING_CONFIG["n_samples"])

    rng = np.random.default_rng(RANDOM_SEED)

    # Terrain features.
    elevation = rng.uniform(
        *TRAINING_CONFIG["elevation_range"],
        n_samples
    )

    slope = rng.uniform(
        *TRAINING_CONFIG["slope_range"],
        n_samples
    )

    aspect = rng.uniform(
        0, 360, n_samples
    )

    fuel_load = rng.uniform(
        0, 1, n_samples
    )

    fuel_min, fuel_max = TRAINING_CONFIG["fuel_type_range"]

    fuel_type = rng.integers(
        fuel_min,
        fuel_max + 1,
        n_samples
    )

    moisture = rng.uniform(
        0, 1, n_samples
    )

    # Weather features.
    wind_speed = rng.uniform(
        *TRAINING_CONFIG["wind_speed_range"],
        n_samples
    )

    wind_alignment = rng.uniform(
        0, 1, n_samples
    )

    temp = rng.uniform(
        *TRAINING_CONFIG["temperature_range"],
        n_samples
    )

    humidity = rng.uniform(
        *TRAINING_CONFIG["humidity_range"],
        n_samples
    )

    # Combine features.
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

    # Temporary heuristic used to generate synthetic labels.
    wind_max = max(
        float(TRAINING_CONFIG["wind_speed_range"][1]), 1.0
    )

    temp_max = max(
        float(TRAINING_CONFIG["temperature_range"][1]), 1.0
    )

    humidity_max = max(
        float(TRAINING_CONFIG["humidity_range"][1]), 1.0
    )

    slope_max = max(
        float(TRAINING_CONFIG["slope_range"][1]), 1.0
    )

    score = (
        1.8 * fuel_load
        + 1.4 * (1 - moisture)
        + 0.7 * wind_alignment * (wind_speed / wind_max)
        + 0.6 * (temp / temp_max)
        + 0.5 * (1 - humidity / humidity_max)
        + 0.3 * (slope / slope_max)
        - 2.0
    )

    probability = 1 / (1 + np.exp(-score))

    y = rng.binomial(1, probability)

    return X.astype(np.float32), y


# ============================================================
# 6. TRAIN RANDOM FOREST MODEL
# ============================================================

def train_model():
    """Train the temporary Random Forest baseline."""

    global _model

    X, y = _make_synthetic_training_data()

    _model = RandomForestClassifier(
        n_estimators=int(MODEL_CONFIG["n_estimators"]),
        max_depth=int(MODEL_CONFIG["max_depth"]),
        min_samples_leaf=int(
            MODEL_CONFIG["min_samples_leaf"]
        ),
        class_weight="balanced_subsample",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )

    _model.fit(X, y)

    return _model


# ============================================================
# 7. IGNITION PROBABILITY
# ============================================================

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


# ============================================================
# 8. RISK PRIOR
# ============================================================

def risk_prior(grid: dict) -> np.ndarray:
    """
    Calculate a terrain and vegetation vulnerability prior.

    This is a heuristic score, not a calibrated probability.
    """

    required = [
        "fuel_load",
        "moisture",
        "slope",
    ]

    for key in required:

        if key not in grid:
            raise ValueError(
                f"Missing risk-prior layer: {key}"
            )

        if np.asarray(grid[key]).shape != (
            GRID_SIZE, GRID_SIZE
        ):
            raise ValueError(
                f"Invalid shape for {key}"
            )

        if not np.all(np.isfinite(grid[key])):
            raise ValueError(
                f"Non-finite values in {key}"
            )

    fuel = np.clip(
        np.asarray(grid["fuel_load"], dtype=np.float32),
        0, 1
    )

    moisture = np.clip(
        np.asarray(grid["moisture"], dtype=np.float32),
        0, 1
    )

    slope_scale = float(
        RISK_CONFIG["slope_scale"]
    )

    if slope_scale <= 0:
        raise ValueError(
            "Risk-prior slope_scale must be positive"
        )

    slope = np.clip(
        np.asarray(grid["slope"], dtype=np.float32)
        / slope_scale,
        0,
        1
    )

    score = (
        float(RISK_CONFIG["fuel_weight"]) * fuel
        + float(RISK_CONFIG["moisture_weight"])
        * (1 - moisture)
        + float(RISK_CONFIG["slope_weight"]) * slope
    )

    return np.clip(
        score, 0, 1
    ).astype(np.float32)


# ============================================================
# 9. SAVE TRAINED MODEL
# ============================================================

def save_model(path="results/ignition_model.joblib"):
    """Save the trained model."""

    import joblib

    global _model

    if _model is None:
        train_model()

    output_path = Path(path)

    if not output_path.is_absolute():
        output_path = BASE_DIR / output_path

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(_model, output_path)


# ============================================================
# 10. LOAD TRAINED MODEL
# ============================================================

def load_model(path="results/ignition_model.joblib"):
    """Load a previously trained model."""

    import joblib

    global _model

    model_path = Path(path)

    if not model_path.is_absolute():
        model_path = BASE_DIR / model_path

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    _model = joblib.load(model_path)

    return _model


# ============================================================
# 11. BURN PROBABILITY
# ============================================================

def burn_probability(
    grid: dict,
    weather,
    ignition_cells,
    n_runs: int,
    cfg: dict = None,
    seed_base: int = None,
    horizon: int = None,
    scenario: dict = None,
) -> np.ndarray:
    """
    Monte Carlo burn-probability map using the Lead's FireSim.

    Runs FireSim `n_runs` times WITHOUT suppression from the same ignition cells with
    different seeds, for `horizon` steps (or until the fire dies out), and returns the
    fraction of runs in which each cell was burning or burnt at the end.

    `scenario` may carry wind_scale / moisture_scale (the forecast conditions). It must
    NOT carry a wind shift: the forecast does not know about a later shift, which is what
    makes the wind-shift scenario a genuine test of the planner's adaptability.

    Returns:
        (64, 64) float32 array in 0..1.
    """

    from src.simulate import FireSim

    if not isinstance(n_runs, (int, np.integer)) or n_runs <= 0:
        raise ValueError("n_runs must be a positive integer")

    ignition_cells = [(int(r), int(c)) for r, c in ignition_cells]

    for r, c in ignition_cells:
        if not (0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE):
            raise ValueError(f"Invalid ignition cell: {(r, c)}")

    bp_cfg = CONFIG.get("burn_probability", {})
    cfg = cfg or CONFIG
    horizon = int(horizon if horizon is not None else bp_cfg.get("horizon_steps", 60))
    seed_base = int(seed_base if seed_base is not None else bp_cfg.get("seed_base", 100000))

    forecast = {
        k: v for k, v in (scenario or {}).items()
        if k in ("wind_scale", "moisture_scale")
    }

    sim = FireSim(cfg)
    acc = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float64)

    for k in range(int(n_runs)):
        sim.reset(grid, weather, ignition_cells, seed_base + k, forecast)

        for _ in range(horizon):
            if sim.done():
                break
            sim.step([])

        acc += (sim.fire_state == 1) | (sim.fire_state == 2)

    return (acc / n_runs).astype(np.float32)


# ============================================================
# 12. MAPS FOR MEMBERS C AND D  (python -m src.model)
# ============================================================

def build_maps(out_dir="data/processed", fig_dir="results/figures", n_runs=None):
    """Write risk_prior.npy and burn_probability.npy ((64, 64) float32, 0..1) plus PNGs.

    risk_prior = normalise(ignition_prob * fuel_load * (1 + slope/slope_scale)).
    burn_probability = FireSim Monte Carlo from the 3 most ignition-prone burnable cells
    (no suppression, forecast weather = first weather row)."""
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = load_grid()
    weather = pd.read_csv(BASE_DIR / CONFIG["paths"]["weather"])
    ip = ignition_prob(grid, weather.iloc[0])
    raw = ip * grid["fuel_load"] * (1 + grid["slope"] / float(RISK_CONFIG["slope_scale"]))
    risk = ((raw - raw.min()) / (raw.max() - raw.min() + 1e-12)).astype(np.float32)

    burnable = (grid["fuel_load"] >= 0.2) & (grid["moisture"] < CONFIG["spread"]["m_ext"])
    score = np.where(burnable, ip, -1.0).ravel()
    ign = [(int(i // GRID_SIZE), int(i % GRID_SIZE)) for i in np.argsort(-score)[:3]]
    n_runs = n_runs or int(CONFIG["burn_probability"]["n_runs"])
    bp = burn_probability(grid, weather, ign, n_runs)

    out, figs = BASE_DIR / out_dir, BASE_DIR / fig_dir
    out.mkdir(parents=True, exist_ok=True); figs.mkdir(parents=True, exist_ok=True)
    np.save(out / "risk_prior.npy", risk); np.save(out / "burn_probability.npy", bp)
    for name, arr in (("ignition_prob", ip), ("risk_prior", risk), ("burn_probability", bp)):
        plt.figure(figsize=(5, 4.4)); plt.imshow(arr, vmin=0, vmax=1, cmap="inferno")
        plt.colorbar(label="0..1"); plt.title(name); plt.tight_layout()
        plt.savefig(figs / f"{name}.png", dpi=120); plt.close()
    return risk, bp, ign


if __name__ == "__main__":
    r, b, ign = build_maps()
    print(f"risk_prior {r.shape} {r.dtype} [{r.min():.2f},{r.max():.2f}]; burn_probability [{b.min():.2f},{b.max():.2f}]; ignitions {ign}")
