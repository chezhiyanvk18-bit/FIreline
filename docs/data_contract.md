# Data contract (frozen at hour 1 - changes need Lead approval)

## data/processed/grid.npz  (every array shape (64, 64); fuel_type is int32,
all other layers are float32)
| key | meaning |
|---|---|
| elevation | metres |
| slope | degrees |
| aspect | degrees, direction the slope faces (0-360) |
| fuel_load | 0..1 normalised vegetation density |
| fuel_type | integer class id |
| moisture | 0..1, higher = wetter = harder to burn |
| risk_prior | 0..1 vulnerability map (Member B) |

## data/processed/weather.csv  (one row per 10-minute step)
step, wind_speed (m/s), wind_dir (deg, direction wind blows FROM), temp_c, humidity_pct

## Fire state grid
0 unburnt | 1 burning | 2 burnt | 3 suppressed / firebreak

## Grid facts
64 x 64 cells, 1 cell = 100 m = 1 ha, 1 step = 10 min.

## Conventions
- Angles: 0 = north, clockwise, everywhere.
- wind_dir = direction wind blows FROM; fire pushed toward wind_dir + 180.
- Uphill direction = aspect + 180 (aspect = direction slope faces downhill). Re-check against dataset definition and document in docs/assumptions.md.

## Interfaces
```python
# Member B (src/model.py)
load_grid() -> dict[str, np.ndarray]
ignition_prob(grid, weather_row) -> np.ndarray          # (64,64) 0..1
burn_probability(grid, weather, ignition_cells, n_runs) # (64,64) 0..1
# Lead (src/simulate.py)
FireSim.reset(grid, weather, ignition_cells, seed)
FireSim.step(actions) -> state   # actions=[{"unit_id","cell":(r,c),"type"}]
FireSim.done() -> bool
# state = {"fire_state":(64,64) int, "step":int, "burning":int, "burned":int}
# Member C (src/agents.py)
class Unit: id, pos, speed, capacity, cooldown_left
plan(state, units, risk_map, strategy) -> actions  # "baseline"|"optimised"
# Member D (app.py): state history, unit paths, risk map, results/metrics.csv
```

## Team rules
main always runs; work on feat/* branches; merge at checkpoints or on Lead say-so; all tunables in config.yaml; every random process takes a seed; stuck >30 min => say so.
