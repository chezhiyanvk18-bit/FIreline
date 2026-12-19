# Checkpoint 1 handoff: simulator v1 (Lead -> Members B, C, D)

Pull `main`, then `git checkout feat/<yours>` and `git merge main`.
Run `python -m src.preprocess` once to create dummy `data/processed/grid.npz` + `weather.csv`.

## Using the simulator
```python
import numpy as np, pandas as pd
from src.config import load_config
from src.simulate import FireSim

cfg = load_config()
z = np.load("data/processed/grid.npz"); grid = {k: z[k] for k in z.files}
weather = pd.read_csv("data/processed/weather.csv")

sim = FireSim(cfg)
state = sim.reset(grid, weather, ignition_cells=[(32, 32)], seed=0)   # optional: scenario={...}
history = [state["fire_state"]]
while not sim.done():
    actions = [{"unit_id": 0, "cell": (30, 30), "type": "suppress"}]  # or "firebreak"; [] for none
    state = sim.step(actions)
    history.append(state["fire_state"])
# state = {"fire_state": (64,64) int8, "step": int, "burning": int, "burned": int}
# fire_state: 0 unburnt | 1 burning | 2 burnt | 3 suppressed/firebreak
# after the run: sim.n_actions, sim.first_action_step, sim.capped
```
Optional `scenario` for reset: `{"wind_shift": True, "wind_shift_at": 30, "wind_shift_deg": 90, "wind_scale": 1.5, "moisture_scale": 0.6}`.

## Member C (agents.py)
- Implement `plan(state, units, risk_map, strategy)` for `"baseline"` and `"optimised"`.
- The harness calls it every step, applies the actions, and moves the unit to the action cell
  (travel = Chebyshev cells * 100 m). Speed, cooldown and capacity are NOT yet enforced: that is yours.
- Test your planner: `python -m src.evaluate --seeds 10 --start 0` (tuning seeds 0-9; report on 100+).
- Suppress covers a 3x3 area (config: suppression.radius_cells). Actions are applied before spread.

## Member D (app.py)
- Use the state history above for the fire animation; `results/metrics.csv`, `summary.csv`
  (mean + 95% CI) and `wilcoxon.csv` come from `python -m src.evaluate`.

## Member B (data)
- Deliver real `grid.npz` + `weather.csv` per docs/data_contract.md. Confirm what `aspect` means
  (direction the slope faces downhill?). The simulator assumes it does; uphill = aspect + 180.
- Hours 6-8 you get a Monte Carlo runner for `burn_probability`.

## Known placeholders
`R0`, `k_w` etc. in configs/config.yaml are NOT calibrated yet (hours 4-6). Numbers on dummy data mean nothing.
