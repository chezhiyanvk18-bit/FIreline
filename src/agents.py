"""Member C: firefighting units, movement rules, baseline and optimised planners.

Integrated with the Lead's FireSim (src/simulate.py) and Member B's model (src/model.py).

Public API (data contract):
    Unit(id, pos, speed, capacity, cooldown_left, ...)
    plan(state, units, risk_map, strategy, params=None) -> [{"unit_id", "cell", "type"}, ...]
        strategy: "baseline" | "optimised"   ("none" = no suppression, reference only)

Constraints (speed, capacity, cooldown, no entering burning cells) are enforced HERE,
because the simulator trusts the actions it receives.

state: FireSim state dict. Besides fire_state/step/burning/burned it carries
    wind_speed (m/s) and wind_dir (deg, direction wind blows FROM, 0 = north, clockwise),
    i.e. the CURRENT observed wind (this is how the planner reacts to a wind shift).
risk_map: dict with burn_probability, risk_prior, fuel, slope (all HxW arrays).
    slope must be normalised to 0..1 (degrees / slope_clip_deg). A bare ndarray is
    accepted and treated as burn_probability.
The planners only see the CURRENT state and Member B's predictions, never the true
future of the run.
"""
from dataclasses import dataclass, field
import heapq
import math
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

UNBURNT, BURNING, BURNED, FIREBREAK = 0, 1, 2, 3   # FireSim: 0 unburnt|1 burning|2 burnt|3 suppressed
NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
ACTION_REACH = 1   # a unit may act on a target within Chebyshev distance 1

DEFAULT_PARAMS = dict(w1=1.0, w2=0.5, w3=0.3, w4=0.3, w5=0.2, lam=2.0,
                      top_k_factor=2.5, switch_margin=0.2, nms_radius=3,
                      predict_ahead=5, predict_min_prob=0.15, danger_window=5,
                      terrain_cost_per_slope=3.0, preempt_suppress=0.0)


# ----------------------------------------------------------------------------
# Unit
# ----------------------------------------------------------------------------
@dataclass
class Unit:
    id: int
    pos: tuple
    speed: int = 2
    capacity: int = 3
    cooldown_left: int = 0
    max_capacity: int = None         # defaults to the starting capacity
    cooldown: int = 2                # steps to wait after an action
    refill_steps: int = 3
    base: tuple = None               # depot to refill at; defaults to the start position
    refilling: bool = False
    refill_left: int = 0
    target: tuple = None
    total_distance: float = 0.0      # in cells (x cell size = metres)
    total_actions: int = 0
    refills: int = 0
    path: list = field(default_factory=list)

    def __post_init__(self):
        self.pos = tuple(self.pos)
        self.path = [self.pos]
        if self.max_capacity is None:
            self.max_capacity = self.capacity
        self.base = tuple(self.base) if self.base is not None else self.pos


def make_units(cfg):
    """Units start at stations spread along the top edge (the Lead's layout) unless
    units.base is given (then they share that depot). Each unit refills at its start."""
    u, n = cfg["units"], cfg["grid"]["size"]
    out = []
    for i in range(u["n_units"]):
        pos = tuple(u["base"]) if u.get("base") else (0, int((i + 0.5) * n / u["n_units"]))
        out.append(Unit(id=i, pos=pos, speed=u["speed_cells_per_step"], capacity=u["capacity"],
                        max_capacity=u["capacity"], cooldown=u["cooldown_steps"],
                        refill_steps=u.get("refill_steps", 3), base=pos))
    return out


def planner_params(cfg):
    """Default planner parameters overridden by config 'planner' (tuned weights live there)."""
    p = dict(DEFAULT_PARAMS)
    p.update(cfg.get("planner", {}))
    return p


def unit_stats(units, cell_m=100.0):
    return {
        "actions": sum(u.total_actions for u in units),
        "distance_cells": sum(u.total_distance for u in units),
        "distance_km": sum(u.total_distance for u in units) * cell_m / 1000.0,
        "refills": sum(u.refills for u in units),
        "per_unit": [{"unit_id": u.id, "actions": u.total_actions,
                      "distance_cells": u.total_distance, "refills": u.refills} for u in units],
    }


def get_paths(units):
    """Per-unit paths for Member D: {unit_id: [(row, col), ...]} (one entry per step)."""
    return {u.id: [tuple(map(int, p)) for p in u.path] for u in units}


# ----------------------------------------------------------------------------
# Movement (A* on 8-connected grid, burning cells masked out)
# ----------------------------------------------------------------------------
def cheb(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def astar(start, target, blocked, cost, reach=ACTION_REACH):
    """Path (excluding start) to the first cell within `reach` of target; [] if already
    there; None if unreachable. Deterministic tie-breaking."""
    H, W = blocked.shape
    start = tuple(start)
    if cheb(start, target) <= reach:
        return []
    openq = [(max(0, cheb(start, target) - reach), 0.0, start[0], start[1])]
    best = {start: 0.0}
    parent = {}
    while openq:
        _, g, r, c = heapq.heappop(openq)
        if g > best.get((r, c), math.inf):
            continue
        if (r, c) != start and cheb((r, c), target) <= reach:
            path = [(r, c)]
            while path[-1] in parent:
                path.append(parent[path[-1]])
            path.pop()                      # drop start
            return path[::-1]
        for dr, dc in NEIGHBOURS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < H and 0 <= nc < W) or blocked[nr, nc]:
                continue
            ng = g + float(cost[nr, nc])
            if ng < best.get((nr, nc), math.inf):
                best[(nr, nc)] = ng
                parent[(nr, nc)] = (r, c)
                heapq.heappush(openq, (ng + max(0, cheb((nr, nc), target) - reach), ng, nr, nc))
    return None


def move_unit(u, target, blocked, cost, reach=ACTION_REACH):
    """Move toward target by at most u.speed cells, never entering a blocked cell."""
    path = astar(u.pos, target, blocked, cost, reach)
    if not path:
        return
    steps = path[:u.speed]
    assert len(steps) <= u.speed, "unit exceeded speed"
    prev = u.pos
    for s in steps:
        assert cheb(prev, s) == 1 and not blocked[s], "illegal move"
        u.total_distance += math.hypot(s[0] - prev[0], s[1] - prev[1])
        prev = s
    u.pos = steps[-1]


def _handle_refill(u, blocked, cost):
    """Return True if the unit is busy refilling / returning to base this step."""
    if not (u.capacity <= 0 or u.refilling):
        return False
    u.target = None
    if u.pos != u.base:
        move_unit(u, u.base, blocked, cost, reach=0)
        return True
    if not u.refilling:
        u.refilling, u.refill_left = True, u.refill_steps
    u.refill_left -= 1
    if u.refill_left <= 0:
        u.capacity, u.refilling = u.max_capacity, False
        u.refills += 1
    return True


# ----------------------------------------------------------------------------
# Baseline: nearest burning cell, no coordination, no prediction
# ----------------------------------------------------------------------------
def _baseline_targets(active, burning):
    cells = np.argwhere(burning)
    out = {}
    for u in active:
        if len(cells) == 0:
            out[u.id] = None
            continue
        d = np.maximum(np.abs(cells[:, 0] - u.pos[0]), np.abs(cells[:, 1] - u.pos[1]))
        idx = np.lexsort((cells[:, 1], cells[:, 0], d))[0]    # nearest, then row, then col
        out[u.id] = (int(cells[idx, 0]), int(cells[idx, 1]))
    return out


# ----------------------------------------------------------------------------
# Optimised: risk-aware scoring + Hungarian assignment + anti-thrashing
# ----------------------------------------------------------------------------
def score_map(state, rm, p, burning):
    """score(cell) = w1*burn_prob + w2*downwind + w3*fuel + w4*risk_prior - w5*danger"""
    fire = state["fire_state"]
    push = math.radians((float(state.get("wind_dir", 0.0)) + 180.0) % 360.0)   # fire is pushed TO
    pr, pc = -math.cos(push), math.sin(push)       # (d_row, d_col); north = -row, east = +col
    dist, (ir, ic) = ndimage.distance_transform_cdt(~burning, metric="chessboard",
                                                    return_indices=True)
    rr, cc = np.indices(fire.shape)
    dr, dc = rr - ir, cc - ic
    nrm = np.hypot(dr, dc)
    cosv = np.where(nrm > 0, (dr * pr + dc * pc) / np.where(nrm > 0, nrm, 1.0), 0.0)
    downwind = np.maximum(0.0, cosv)
    danger = ndimage.uniform_filter(burning.astype(float), size=int(p["danger_window"]),
                                    mode="constant")
    score = (p["w1"] * rm["burn_probability"] + p["w2"] * downwind + p["w3"] * rm["fuel"]
             + p["w4"] * rm["risk_prior"] - p["w5"] * danger)
    return score, dist


def _optimised_targets(active, ready, state, rm, p, burning):
    fire = state["fire_state"]
    step = int(state["step"])
    unburnt = fire == UNBURNT
    if not burning.any():
        return {u.id: None for u in active}
    score, dist = score_map(state, rm, p, burning)

    valid = unburnt | burning                              # suppressed (3) / burnt (2) cells are done

    peri = burning & ndimage.binary_dilation(unburnt, structure=np.ones((3, 3), bool))
    frontier = unburnt & (dist == 1)
    predicted = (unburnt & (dist >= 2) & (dist <= p["predict_ahead"])
                 & (rm["burn_probability"] >= p["predict_min_prob"]))
    cand_mask = peri | frontier | predicted

    ready_units = [u for u in active if ready[u.id] and u.capacity > 0]
    busy_units = [u for u in active if u not in ready_units]

    out = {}
    claimed = []
    for u in busy_units:                                   # cooldown: keep target if still valid
        t = u.target if (u.target is not None and valid[u.target]) else None
        u.target, out[u.id] = t, t
        if t is not None:
            claimed.append(t)

    ys, xs = np.nonzero(cand_mask)
    order = np.lexsort((xs, ys, -score[ys, xs]))           # best score first, deterministic
    K = max(len(ready_units), int(math.ceil(p["top_k_factor"] * len(ready_units))))
    cands, selected = [], list(claimed)
    for i in order:                                        # non-max suppression: spread targets
        cell = (int(ys[i]), int(xs[i]))
        if any(cheb(cell, s) < p["nms_radius"] for s in selected):
            continue
        cands.append(cell)
        selected.append(cell)
        if len(cands) >= K:
            break

    assign = {}
    if ready_units and cands:
        cost = np.zeros((len(ready_units), len(cands)))
        for i, u in enumerate(ready_units):
            for j, cell in enumerate(cands):
                travel = max(0, cheb(u.pos, cell) - ACTION_REACH) / max(u.speed, 1)
                cost[i, j] = travel - p["lam"] * score[cell]
        rows, cols = linear_sum_assignment(cost)
        assign = {ready_units[i].id: cands[j] for i, j in zip(rows, cols)}

    taken = set(claimed)
    for u in ready_units:                                  # anti-thrashing, in unit-id order
        new = assign.get(u.id)
        cur = u.target if (u.target is not None and valid[u.target]
                           and u.target not in taken) else None
        if cur is not None and (new is None or (new != cur and
                score[new] < score[cur] + p["switch_margin"] * abs(score[cur]))):
            chosen = cur
        else:
            chosen = new if (new is not None and new not in taken) else None
        u.target, out[u.id] = chosen, chosen
        if chosen is not None:
            taken.add(chosen)
    return out


# ----------------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------------
def _as_riskmap(risk_map, shape):
    if risk_map is None:
        risk_map = np.zeros(shape)
    if isinstance(risk_map, np.ndarray):
        risk_map = {"burn_probability": risk_map}
    z = np.zeros(shape)
    return {"burn_probability": risk_map.get("burn_probability", z),
            "risk_prior": risk_map.get("risk_prior", z),
            "fuel": risk_map.get("fuel", z), "slope": risk_map.get("slope", z)}


def plan(state, units, risk_map, strategy, params=None):
    if strategy not in ("baseline", "optimised", "none"):
        raise ValueError(f"unknown strategy {strategy!r}")
    p = {**DEFAULT_PARAMS, **(params or {})}
    fire = np.asarray(state["fire_state"])
    step = int(state["step"])
    burning = fire == BURNING
    rm = _as_riskmap(risk_map, fire.shape)
    cost = 1.0 + p["terrain_cost_per_slope"] * rm["slope"]
    ready = {u.id: u.cooldown_left == 0 for u in units}
    actions = []

    active = []
    for u in sorted(units, key=lambda x: x.id):
        if strategy == "none":
            continue
        if not _handle_refill(u, burning, cost):
            active.append(u)

    if strategy == "baseline":
        targets = _baseline_targets(active, burning)
    elif strategy == "optimised":
        targets = _optimised_targets(active, ready, state, rm, p, burning)
    else:
        targets = {}

    for u in active:
        t = targets.get(u.id)
        if t is None:
            continue
        move_unit(u, t, burning, cost)
        if cheb(u.pos, t) <= ACTION_REACH and ready[u.id] and u.capacity > 0:
            assert u.cooldown_left == 0 and u.capacity > 0
            if strategy == "baseline":
                typ = "suppress"
            else:
                near_fire = burning[t] or (fire[t] == UNBURNT and _adjacent_to(burning, t))
                typ = "suppress" if (near_fire or p.get("preempt_suppress", 0.0) >= 0.5) else "firebreak"
            actions.append({"unit_id": u.id, "cell": (int(t[0]), int(t[1])), "type": typ})
            u.capacity -= 1
            u.cooldown_left = u.cooldown
            u.total_actions += 1
            assert u.capacity >= 0

    for u in units:                                        # cooldown ticks once per step
        if not ready[u.id]:
            u.cooldown_left = max(0, u.cooldown_left - 1)
        u.path.append(u.pos)
    return actions


def _adjacent_to(mask, cell):
    r, c = cell
    H, W = mask.shape
    return bool(mask[max(r - 1, 0):min(r + 2, H), max(c - 1, 0):min(c + 2, W)].any())
