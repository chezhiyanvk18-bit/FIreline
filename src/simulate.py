"""Lead: FireSim - probabilistic cellular automaton, Rothermel-informed.

Fire state: 0 unburnt | 1 burning | 2 burnt | 3 suppressed / firebreak
Angles: 0 = north, clockwise, degrees.
wind_dir = direction wind blows FROM -> fire is pushed toward wind_dir + 180.
aspect   = direction the slope FACES (downhill) -> uphill = aspect + 180.

Per burning cell i and neighbour j, each step:
  ROS_ij = R0 * fuel[j] * max(0, 1 - moisture[j]/m_ext)
              * exp(k_w * wind_speed * cos(theta))
              * exp(k_s * tan(slope_along))          (slope taken at source cell i)
  p_ij   = 1 - exp(-ROS_ij * step_min / dist_ij)
Cell j ignites if any burning neighbour succeeds (independent trials).
"""
import numpy as np

UNBURNT, BURNING, BURNT, SUPPRESSED = 0, 1, 2, 3

# (dr, dc); row index grows southward, column index grows eastward
DIRS = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]


def _shift(a, dr, dc, fill=0):
    """out[r, c] = a[r - dr, c - dc]  (moves values one step in direction (dr, dc))."""
    n, m = a.shape
    out = np.full_like(a, fill)
    out[max(dr, 0):n + min(dr, 0), max(dc, 0):m + min(dc, 0)] = \
        a[max(-dr, 0):n + min(-dr, 0), max(-dc, 0):m + min(-dc, 0)]
    return out


def bearing(dr, dc):
    """Compass bearing of a move: north (dr=-1) = 0, east (dc=+1) = 90."""
    return float(np.degrees(np.arctan2(dc, -dr)) % 360)


class FireSim:
    def __init__(self, config: dict):
        self.cfg = config
        self.n = config["grid"]["size"]
        self.state_ = None

    # ------------------------------------------------------------------ reset
    def reset(self, grid, weather, ignition_cells, seed, scenario=None):
        """scenario (optional) overrides: wind_shift (bool), wind_shift_at, wind_shift_deg,
        wind_scale, moisture_scale. Defaults come from config['wind_shift']."""
        c, sp = self.cfg, self.cfg["spread"]
        sc = dict(scenario or {})
        n = self.n
        self.rng = np.random.default_rng(seed)

        self.wind_speed = np.asarray(weather["wind_speed"], dtype=float) * sc.get("wind_scale", 1.0)
        self.wind_dir = np.asarray(weather["wind_dir"], dtype=float)
        ws = c.get("wind_shift", {})
        self.shift_on = sc.get("wind_shift", ws.get("enabled", False))
        self.shift_at = sc.get("wind_shift_at", ws.get("at_step", 30))
        self.shift_deg = sc.get("wind_shift_deg", ws.get("rotate_deg", 90))

        self.fuel = np.array(grid["fuel_load"], dtype=np.float32)
        moisture = np.clip(np.array(grid["moisture"], dtype=np.float32) * sc.get("moisture_scale", 1.0), 0, 1)

        moist_f = np.maximum(0.0, 1.0 - moisture / sp["m_ext"])
        base = sp["R0"] * self.fuel * moist_f                       # target-frame static part

        slope = np.array(grid["slope"], dtype=float)
        uphill = (np.array(grid["aspect"], dtype=float) + 180.0) % 360.0
        clip = sp.get("slope_clip_deg", 45.0)

        self.bearings, self.dists, self.static = [], [], []
        for dr, dc in DIRS:
            b = bearing(dr, dc)
            along = np.clip(slope * np.cos(np.radians(b - uphill)), -clip, clip)
            slope_f_src = np.exp(sp["k_s"] * np.tan(np.radians(along)))
            slope_f = _shift(slope_f_src, dr, dc, fill=1.0)          # slope of the SOURCE cell
            self.bearings.append(b)
            self.dists.append(c["grid"]["cell_m"] * (np.sqrt(2) if dr and dc else 1.0))
            self.static.append(base * slope_f)

        self.fire_state = np.zeros((n, n), dtype=np.int8)
        self.burn_left = np.zeros((n, n), dtype=np.int16)
        self.t = 0
        self.n_actions = 0
        self.first_action_step = None
        self.ignition_step = 0
        for r, col in ignition_cells:
            self._ignite_cell(r, col)
        return self._state()

    # ------------------------------------------------------------------- wind
    def current_wind(self, t=None):
        t = self.t if t is None else t
        i = min(t, len(self.wind_speed) - 1)
        wd = self.wind_dir[i]
        if self.shift_on and t >= self.shift_at:
            wd = (wd + self.shift_deg) % 360.0
        return float(self.wind_speed[i]), float(wd)

    # ------------------------------------------------------------------- step
    def step(self, actions=()):
        sp = self.cfg["spread"]
        self._apply_actions(actions)

        ws, wd = self.current_wind()
        push = (wd + 180.0) % 360.0
        step_min = self.cfg["grid"]["step_min"]
        burning = (self.fire_state == BURNING)

        no_ignite = np.ones((self.n, self.n))
        if burning.any():
            for (dr, dc), b, dist, static in zip(DIRS, self.bearings, self.dists, self.static):
                wind_f = np.exp(sp["k_w"] * ws * np.cos(np.radians(b - push)))
                p = 1.0 - np.exp(-static * wind_f * step_min / dist)
                src = _shift(burning.astype(float), dr, dc)
                no_ignite *= 1.0 - src * p
        p_ign = 1.0 - no_ignite
        new = (self.fire_state == UNBURNT) & (self.fuel > 0) & (self.rng.random((self.n, self.n)) < p_ign)

        # age existing fire, then add new ignitions
        self.burn_left[burning] -= 1
        done_burning = burning & (self.burn_left <= 0)
        self.fire_state[done_burning] = BURNT
        for r, col in zip(*np.nonzero(new)):
            self._ignite_cell(r, col)

        self.t += 1
        return self._state()

    def done(self) -> bool:
        return bool((self.fire_state == BURNING).sum() == 0) or self.t >= self.cfg["simulation"]["max_steps"]

    @property
    def capped(self) -> bool:
        """True if the step cap ended the run while fire was still burning."""
        return self.t >= self.cfg["simulation"]["max_steps"] and bool((self.fire_state == BURNING).any())

    # --------------------------------------------------------------- internals
    def _ignite_cell(self, r, c):
        sp = self.cfg["spread"]
        self.fire_state[r, c] = BURNING
        f = float(np.clip(self.fuel[r, c], 0, 1))
        self.burn_left[r, c] = int(round(sp["t_burn_min"] + f * (sp["t_burn_max"] - sp["t_burn_min"])))

    def _apply_actions(self, actions):
        rad = self.cfg["suppression"]["radius_cells"]
        zero = self.cfg["suppression"]["firebreak_zeroes_fuel"]
        for a in actions:
            r, c = a["cell"]
            if not (0 <= r < self.n and 0 <= c < self.n):
                continue
            if a["type"] == "suppress":
                rs, cs = slice(max(r - rad, 0), r + rad + 1), slice(max(c - rad, 0), c + rad + 1)
                region = self.fire_state[rs, cs]
                hit = region != BURNT
                region[hit] = SUPPRESSED
                self.burn_left[rs, cs][hit] = 0
            elif a["type"] == "firebreak":
                if self.fire_state[r, c] == UNBURNT:
                    self.fire_state[r, c] = SUPPRESSED
                    if zero:
                        self.fuel[r, c] = 0.0
            else:
                raise ValueError(f"unknown action type {a['type']!r}")
            self.n_actions += 1
            if self.first_action_step is None:
                self.first_action_step = self.t

    def _state(self):
        fs = self.fire_state
        ws, wd = self.current_wind()      # observed wind for the coming step (incl. any wind shift)
        return {"fire_state": fs.copy(), "step": self.t,
                "burning": int((fs == BURNING).sum()),
                "burned": int(((fs == BURNING) | (fs == BURNT)).sum()),
                "wind_speed": ws, "wind_dir": wd}      # wind_dir = direction wind blows FROM
