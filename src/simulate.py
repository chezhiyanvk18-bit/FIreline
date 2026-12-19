"""Lead: FireSim. STUB - returns valid dummy state; spread engine comes in hours 1-2.

Fire state: 0 unburnt | 1 burning | 2 burnt | 3 suppressed/firebreak
Angles: 0 = north, clockwise. wind_dir = direction wind blows FROM
(fire pushed toward wind_dir + 180).
"""
import numpy as np

UNBURNT, BURNING, BURNT, SUPPRESSED = 0, 1, 2, 3

class FireSim:
    def __init__(self, config: dict):
        self.cfg = config

    def reset(self, grid, weather, ignition_cells, seed):
        n = self.cfg["grid"]["size"]
        self.grid, self.weather = grid, weather
        self.rng = np.random.default_rng(seed)
        self.fire_state = np.zeros((n, n), dtype=np.int8)
        for r, c in ignition_cells:
            self.fire_state[r, c] = BURNING
        self.t = 0
        return self._state()

    def step(self, actions):
        """actions = [{"unit_id": i, "cell": (r, c), "type": "suppress"|"firebreak"}]"""
        self.t += 1
        return self._state()  # TODO hours 1-2: spread engine

    def done(self) -> bool:
        return bool((self.fire_state == BURNING).sum() == 0) or self.t >= self.cfg["simulation"]["max_steps"]

    def _state(self):
        fs = self.fire_state
        return {"fire_state": fs.copy(), "step": self.t,
                "burning": int((fs == BURNING).sum()),
                "burned": int(((fs == BURNING) | (fs == BURNT)).sum())}
