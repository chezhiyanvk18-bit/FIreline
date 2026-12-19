a
"""Fireline CSV preprocessing pipeline.

Input:
    data/raw/terrain.csv
    data/raw/weather.csv

Output:
    data/processed/grid.npz
    data/processed/weather.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

GRID_SIZE = 64
GRID_CELLS = GRID_SIZE * GRID_SIZE


# --------------------------------------------------
# DATA CONTRACT
# --------------------------------------------------

LAYERS = [
    "elevation",
    "slope",
    "aspect",
    "fuel_load",
    "fuel_type",
    "moisture",
    "risk_prior",
]

WEATHER_COLUMNS = [
    "step",
    "wind_speed",
    "wind_dir",
    "temp_c",
    "humidity_pct",
]


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

def validate_columns(df, required, filename):
    """Check whether all required CSV columns exist."""

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"{filename}: missing columns: {sorted(missing)}"
        )


def validate_numeric(df, columns, filename):
    """Check for non-numeric or invalid values."""

    for column in columns:
        df[column] = pd.to_numeric(
            df[column], errors="raise"
        )

        if not np.isfinite(df[column].to_numpy()).all():
            raise ValueError(
                f"{filename}: invalid values in {column}"
            )


# --------------------------------------------------
# TERRAIN CSV LOADER
# --------------------------------------------------

def load_terrain_csv(path):
    """Load and validate the 64x64 terrain grid."""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Terrain CSV not found: {path}"
        )

    df = pd.read_csv(path)

    validate_columns(df, LAYERS, path.name)

    validate_numeric(df, LAYERS, path.name)

    if len(df) != GRID_CELLS:
        raise ValueError(
            f"Terrain CSV must contain exactly "
            f"{GRID_CELLS} rows. Found {len(df)}."
        )

    grid = {}

    for layer in LAYERS:

        values = df[layer].to_numpy()

        # Fuel type must contain positive integer IDs.
        if layer == "fuel_type":

            if (
                (values < 1).any()
                or not np.equal(
                    values, np.floor(values)
                ).all()
            ):
                raise ValueError(
                    "fuel_type must contain positive integer IDs."
                )

            dtype = np.int32

        else:
            dtype = np.float32

        grid[layer] = values.reshape(
            GRID_SIZE, GRID_SIZE
        ).astype(dtype)

    return grid


# --------------------------------------------------
# WEATHER CSV LOADER
# --------------------------------------------------

def load_weather_csv(path):
    """Load and validate weather time-series data."""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Weather CSV not found: {path}"
        )

    df = pd.read_csv(path)

    validate_columns(
        df, WEATHER_COLUMNS, path.name
    )

    validate_numeric(
        df, WEATHER_COLUMNS, path.name
    )

    if df.empty:
        raise ValueError(
            "Weather CSV cannot be empty."
        )

    if (df["wind_speed"] < 0).any():
        raise ValueError(
            "wind_speed cannot be negative."
        )

    if not df["step"].apply(
        lambda x: float(x).is_integer()
    ).all():
        raise ValueError(
            "Weather step values must be integers."
        )

    if (df["step"] < 0).any():
        raise ValueError(
            "Weather step values cannot be negative."
        )

    if (
        (df["humidity_pct"] < 0).any()
        or (df["humidity_pct"] > 100).any()
    ):
        raise ValueError(
            "humidity_pct must be between 0 and 100."
        )

    if (
        (df["wind_dir"] < 0).any()
        or (df["wind_dir"] > 360).any()
    ):
        raise ValueError(
            "wind_dir must be between 0 and 360."
        )

    df["step"] = df["step"].astype(np.int32)

    return df[WEATHER_COLUMNS].copy()


# --------------------------------------------------
# MAIN PREPROCESSING PIPELINE
# --------------------------------------------------

def preprocess(
    terrain_path=None,
    weather_path=None
):
    """Convert raw CSV files into simulation-ready data."""

    if terrain_path is None:
        terrain_path = RAW_DIR / "terrain.csv"

    if weather_path is None:
        weather_path = RAW_DIR / "weather.csv"

    # Create output directory.
    PROCESSED_DIR.mkdir(
        parents=True, exist_ok=True
    )

    # Load input datasets.
    grid = load_terrain_csv(terrain_path)

    weather = load_weather_csv(weather_path)

    # Save terrain grid.
    np.savez_compressed(
        PROCESSED_DIR / "grid.npz",
        **grid
    )

    # Save weather dataset.
    weather.to_csv(
        PROCESSED_DIR / "weather.csv",
        index=False
    )

    print("\nPreprocessing completed successfully.")

    print(f"Terrain layers: {len(grid)}")
    print(
        f"Grid dimensions: {GRID_SIZE} x {GRID_SIZE}"
    )

    print(
        f"Weather records: {len(weather)}"
    )

    print(
        f"Output directory: {PROCESSED_DIR}"
    )

    return grid, weather


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    preprocess()
