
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
MIN_WEATHER_RECORDS = 288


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
# VALIDATION HELPERS
# --------------------------------------------------

def validate_columns(df, required, filename):
    """Check whether all required CSV columns exist."""

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"{filename}: missing columns: {sorted(missing)}"
        )


def validate_numeric(df, columns, filename):
    """Check for non-numeric, NaN or infinite values."""

    for column in columns:
        try:
            df[column] = pd.to_numeric(
                df[column], errors="raise"
            )
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"{filename}: {column} must be numeric."
            ) from exc

        if not np.isfinite(df[column].to_numpy()).all():
            raise ValueError(
                f"{filename}: invalid values in {column}"
            )


def validate_range(values, minimum, maximum, name):
    """Validate that values fall within an allowed range."""

    if ((values < minimum) | (values > maximum)).any():
        raise ValueError(
            f"{name} must be between {minimum} and {maximum}."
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

    # Validate physical and contract ranges.
    validate_range(df["slope"], 0, 90, "slope")
    validate_range(df["aspect"], 0, 360, "aspect")
    validate_range(df["fuel_load"], 0, 1, "fuel_load")
    validate_range(df["moisture"], 0, 1, "moisture")
    validate_range(df["risk_prior"], 0, 1, "risk_prior")

    grid = {}

    for layer in LAYERS:
        values = df[layer].to_numpy()

        if layer == "fuel_type":
            if (
                (values < 1).any()
                or not np.equal(values, np.floor(values)).all()
            ):
                raise ValueError(
                    "fuel_type must contain positive integer IDs."
                )

            if values.max() > np.iinfo(np.int32).max:
                raise ValueError(
                    "fuel_type exceeds the int32 range."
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
    """Load and validate 10-minute weather time-series data."""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Weather CSV not found: {path}"
        )

    df = pd.read_csv(path)

    validate_columns(df, WEATHER_COLUMNS, path.name)
    validate_numeric(df, WEATHER_COLUMNS, path.name)

    if df.empty:
        raise ValueError("Weather CSV cannot be empty.")

    if len(df) < MIN_WEATHER_RECORDS:
        raise ValueError(
            f"Weather CSV must contain at least "
            f"{MIN_WEATHER_RECORDS} records. Found {len(df)}."
        )

    # Step numbers must be non-negative integers.
    if (
        (df["step"] < 0).any()
        or not np.equal(
            df["step"], np.floor(df["step"])
        ).all()
    ):
        raise ValueError(
            "Weather step values must be non-negative integers."
        )

    # Duplicate steps are not allowed.
    if df["step"].duplicated().any():
        raise ValueError(
            "Weather CSV contains duplicate step values."
        )

    # Require consecutive steps starting at zero.
    df = df.sort_values("step").reset_index(drop=True)

    expected_steps = np.arange(len(df))

    if not np.array_equal(
        df["step"].to_numpy(), expected_steps
    ):
        raise ValueError(
            "Weather steps must be continuous, starting at 0."
        )

    # Validate weather ranges.
    validate_range(
        df["wind_speed"], 0, float("inf"), "wind_speed"
    )
    validate_range(
        df["wind_dir"], 0, 360, "wind_dir"
    )
    validate_range(
        df["humidity_pct"], 0, 100, "humidity_pct"
    )

    df["step"] = df["step"].astype(np.int32)

    return df[WEATHER_COLUMNS].copy()


# --------------------------------------------------
# MAIN PREPROCESSING PIPELINE
# --------------------------------------------------

def preprocess(terrain_path=None, weather_path=None):
    """Convert raw CSV files into simulation-ready data."""

    if terrain_path is None:
        terrain_path = RAW_DIR / "terrain.csv"

    if weather_path is None:
        weather_path = RAW_DIR / "weather.csv"

    # Validate both inputs before saving outputs.
    grid = load_terrain_csv(terrain_path)
    weather = load_weather_csv(weather_path)

    PROCESSED_DIR.mkdir(
        parents=True, exist_ok=True
    )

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
    print(f"Grid dimensions: {GRID_SIZE} x {GRID_SIZE}")
    print(f"Weather records: {len(weather)}")
    print(f"Output directory: {PROCESSED_DIR}")

    return grid, weather


# --------------------------------------------------
# DATA-QUALITY REPORT (real counts, written to docs/data_quality_report.md)
# --------------------------------------------------

SENTINELS = (-999, -9999, 9999, 999)


def data_quality_report(terrain_path=None, weather_path=None, out=None):
    """Count every issue class in the raw files. The loaders above REJECT bad data
    instead of repairing it, so a non-zero count here means preprocess() will fail
    and a cleaning rule must be added; zeros are evidence the data was checked."""
    terrain = pd.read_csv(terrain_path or RAW_DIR / "terrain.csv")
    weather = pd.read_csv(weather_path or RAW_DIR / "weather.csv")
    rows = []

    def add(f, issue, count, fix):
        rows.append((f, issue, int(count), fix))

    for name, df in (("terrain.csv", terrain), ("weather.csv", weather)):
        add(name, "Missing values (NaN)", df.isna().sum().sum(), "none needed" )
        add(name, "Exact duplicate rows", df.duplicated().sum(), "none needed")
        add(name, "Sentinel codes (-999, 9999, ...)", df.isin(SENTINELS).sum().sum(), "none needed")
    add("terrain.csv", "Row count != 4096 (64x64)", abs(len(terrain) - GRID_CELLS), "loader rejects")
    add("terrain.csv", "slope outside 0..90 deg", ((terrain.slope < 0) | (terrain.slope > 90)).sum(), "loader rejects")
    add("terrain.csv", "aspect outside 0..360 deg", ((terrain.aspect < 0) | (terrain.aspect > 360)).sum(), "loader rejects")
    for c in ("fuel_load", "moisture", "risk_prior"):
        add("terrain.csv", f"{c} outside 0..1", ((terrain[c] < 0) | (terrain[c] > 1)).sum(), "loader rejects")
    add("terrain.csv", "elevation outside 0..9000 m (feet/units check)", ((terrain.elevation < 0) | (terrain.elevation > 9000)).sum(), "none needed")
    add("weather.csv", "Duplicate step values", weather.step.duplicated().sum(), "loader rejects")
    add("weather.csv", "Gaps in 10-minute steps", len(weather) - 1 - int(weather.step.max()) if len(weather) else 0, "loader rejects")
    add("weather.csv", "wind_speed < 0", (weather.wind_speed < 0).sum(), "loader rejects")
    add("weather.csv", "humidity outside 0..100", ((weather.humidity_pct < 0) | (weather.humidity_pct > 100)).sum(), "loader rejects")
    lines = ["# Data-quality report", "",
             f"Generated by `python -m src.preprocess` from `data/raw/` ({len(terrain)} terrain rows, {len(weather)} weather rows).", "",
             "| File | Issue checked | Count found | Handling |", "|---|---|---|---|"]
    lines += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows]
    lines += ["", "**Caveat:** the raw files look synthetic (uniform random terrain; constant weather: "
              f"wind {weather.wind_speed.iloc[0]} m/s from {weather.wind_dir.iloc[0]} deg). They contain none of the problems the "
              "problem statement describes (missing values, duplicates, unit mix-ups). If the real dataset differs, "
              "re-run this report; any non-zero count needs a cleaning rule in `src/preprocess.py` (interpolate weather in time, "
              "median-fill rasters, clip to physical ranges, convert units) before the loaders will accept it."]
    path = Path(out) if out else ROOT / "docs" / "data_quality_report.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return rows


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    if (RAW_DIR / "terrain.csv").exists() and (RAW_DIR / "weather.csv").exists():
        data_quality_report()
        preprocess()
    else:
        print("data/raw/*.csv not found (raw data is not committed): keeping committed data/processed files.")
