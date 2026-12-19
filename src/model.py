"""Member B: risk / ignition / burn-probability model. STUB (dummy values)."""
import numpy as np

def load_grid(path="data/processed/grid.npz") -> dict:
    z = np.load(path)
    return {k: z[k] for k in z.files}

def ignition_prob(grid: dict, weather_row) -> np.ndarray:
    """(64,64) in 0..1"""
    return np.full((64, 64), 0.01, dtype=np.float32)

def burn_probability(grid: dict, weather, ignition_cells, n_runs: int) -> np.ndarray:
    """(64,64) in 0..1. Real version calls FireSim Monte Carlo."""
    return np.full((64, 64), 0.1, dtype=np.float32)
