"""Member B: raw data -> data/processed/grid.npz + weather.csv. STUB."""
import numpy as np
import pandas as pd

LAYERS = ["elevation", "slope", "aspect", "fuel_load", "fuel_type", "moisture", "risk_prior"]

def make_dummy_grid(size=64, seed=0):
    rng = np.random.default_rng(seed)
    g = {k: rng.random((size, size)).astype(np.float32) for k in LAYERS}
    g["fuel_type"] = rng.integers(1, 5, (size, size)).astype(np.float32)
    g["aspect"] = (g["aspect"] * 360).astype(np.float32)
    g["slope"] = (g["slope"] * 30).astype(np.float32)
    g["elevation"] = (g["elevation"] * 500).astype(np.float32)
    return g

def make_dummy_weather(n_steps=288):
    return pd.DataFrame({"step": range(n_steps), "wind_speed": 5.0, "wind_dir": 270.0,
                         "temp_c": 30.0, "humidity_pct": 30.0})

def main():
    np.savez("data/processed/grid.npz", **make_dummy_grid())
    make_dummy_weather().to_csv("data/processed/weather.csv", index=False)

if __name__ == "__main__":
    main()
