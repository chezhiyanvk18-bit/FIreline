import numpy as np
import pytest
from src.agents import Unit, plan, astar, cheb, make_units, planner_params, score_map
from src.config import load_config
from src.evaluate import run_one, load_inputs

CFG = load_config(use_tuned=False)


def blank_state(burn_cells=(), step=0, shape=(64, 64), wind_dir=0.0):
    """wind_dir = direction the wind blows FROM (0 = north, clockwise), as in FireSim states."""
    f = np.zeros(shape, dtype=np.int8)
    for r, c in burn_cells:
        f[r, c] = 1
    return {"fire_state": f, "step": step, "burning": len(burn_cells), "burned": len(burn_cells),
            "wind_dir": wind_dir, "wind_speed": 5.0}


def mk(i=0, pos=(10, 10), **kw):
    return Unit(id=i, pos=pos, speed=3, capacity=10, max_capacity=10, cooldown=2, base=(10, 10), **kw)


@pytest.mark.parametrize("strategy", ["baseline", "optimised"])
def test_speed_never_exceeded(strategy):
    u = mk(pos=(0, 0))
    st = blank_state([(50, 50)])
    prev = u.pos
    for t in range(15):
        st["step"] = t
        plan(st, [u], np.full((64, 64), 0.5), strategy)
        assert cheb(prev, u.pos) <= u.speed
        prev = u.pos


@pytest.mark.parametrize("strategy", ["baseline", "optimised"])
def test_cooldown_blocks_actions_and_capacity_never_negative(strategy):
    u = mk(pos=(20, 20))
    st = blank_state([(21, 21)])
    acted_steps = []
    for t in range(40):
        st["step"] = t
        before = u.cooldown_left
        acts = plan(st, [u], np.full((64, 64), 0.5), strategy)
        if acts:
            assert before == 0, "unit acted while on cooldown"
            acted_steps.append(t)
        assert u.capacity >= 0
        st["fire_state"][21, 21] = 1       # keep the target burning
    assert all(b - a >= u.cooldown + 1 for a, b in zip(acted_steps, acted_steps[1:]))


def test_units_never_enter_burning_cells():
    burn = [(r, 30) for r in range(10, 50)]           # a burning wall
    st = blank_state(burn)
    u = mk(pos=(30, 10))
    for t in range(20):
        st["step"] = t
        plan(st, [u], np.full((64, 64), 0.5), "baseline")
        assert st["fire_state"][u.pos] != 1


def test_astar_avoids_blocked_and_reports_unreachable():
    blocked = np.zeros((10, 10), bool)
    blocked[:, 5] = True
    cost = np.ones((10, 10))
    assert astar((5, 0), (5, 9), blocked, cost) is None
    blocked[0, 5] = False
    p = astar((5, 0), (5, 9), blocked, cost)
    assert p and all(not blocked[c] for c in p)


def test_baseline_picks_nearest_burning_cell_with_deterministic_tie_break():
    st = blank_state([(10, 14), (10, 6)])              # both 4 away from the unit
    u = mk(0, (10, 10))
    plan(st, [u], None, "baseline")
    assert u.pos[1] < 10, "tie must break to the smaller (row, col): cell (10, 6)"
    st2 = blank_state([(10, 11), (40, 40)])            # clearly nearest wins
    v = mk(0, (10, 10))
    acts = plan(st2, [v], None, "baseline")
    assert acts and acts[0]["cell"] == (10, 11) and acts[0]["type"] == "suppress"


def test_optimised_never_assigns_duplicate_targets():
    st = blank_state([(30, 30), (30, 31), (31, 30), (31, 31), (32, 32)])
    units = [mk(i, (30, 20 + i)) for i in range(5)]
    acts = plan(st, units, np.random.default_rng(0).random((64, 64)), "optimised")
    targets = [u.target for u in units if u.target is not None]
    assert len(targets) == len(set(targets))


def test_refill_cycle_restores_capacity():
    u = mk(pos=(10, 10))
    u.capacity = 0
    st = blank_state([(40, 40)])
    for t in range(6):
        st["step"] = t
        plan(st, [u], None, "baseline")
    assert u.capacity == u.max_capacity and u.refills == 1


@pytest.mark.parametrize("strategy", ["baseline", "optimised"])
def test_deterministic_runs(strategy):
    grid, weather, _ = load_inputs(CFG)
    a = run_one(CFG, grid, weather, 3, strategy, "wind_shift")
    b = run_one(CFG, grid, weather, 3, strategy, "wind_shift")
    assert a == b


def test_strategy_validation():
    with pytest.raises(ValueError):
        plan(blank_state(), [mk()], None, "magic")


def test_downwind_score_follows_the_lead_wind_convention():
    """wind_dir = FROM. Wind FROM the west (270) pushes fire EAST, so cells east of the
    fire must get a higher downwind exposure than cells west of it."""
    st = blank_state([(32, 32)], wind_dir=270.0)
    burning = st["fire_state"] == 1
    z = np.zeros((64, 64))
    rm = {"burn_probability": z, "risk_prior": z, "fuel": z, "slope": z}
    p = dict(planner_params(CFG), w1=0, w2=1.0, w3=0, w4=0, w5=0)
    score, _ = score_map(st, rm, p, burning)
    assert score[32, 38] > 0.9 and score[32, 26] == 0.0
    st["wind_dir"] = 0.0                                  # wind FROM north -> pushes south
    score, _ = score_map(st, rm, p, burning)
    assert score[38, 32] > 0.9 and score[26, 32] == 0.0


def test_make_units_uses_lead_config_and_distinct_stations():
    units = make_units(CFG)
    assert len(units) == CFG["units"]["n_units"]
    assert all(u.speed == CFG["units"]["speed_cells_per_step"] and u.capacity == CFG["units"]["capacity"]
               and u.cooldown == CFG["units"]["cooldown_steps"] for u in units)
    assert len({u.pos for u in units}) == len(units)


def test_actions_are_accepted_by_firesim_and_constraints_hold_in_a_full_run():
    from src.simulate import FireSim
    from src.evaluate import initial_conditions
    grid, weather, _ = load_inputs(CFG)
    ign = initial_conditions(grid, 5, 1, CFG["spread"]["m_ext"])
    sim = FireSim(CFG)
    state = sim.reset(grid, weather, ign, 5)
    units = make_units(CFG)
    z = np.zeros((64, 64))
    rm = {"burn_probability": z, "risk_prior": z, "fuel": grid["fuel_load"].astype(float), "slope": z}
    last = {u.id: u.pos for u in units}
    while not sim.done():
        acts = plan(state, units, rm, "optimised")
        assert len({a["unit_id"] for a in acts}) == len(acts)       # one action per unit per step
        for u in units:
            assert cheb(last[u.id], u.pos) <= u.speed and 0 <= u.capacity <= u.max_capacity
            last[u.id] = u.pos
        state = sim.step(acts)
