import numpy as np
import pytest
from src.config import load_config
from src.simulate import FireSim, bearing, BURNING, BURNT, SUPPRESSED

N = 64
C = (32, 32)


def flat_grid(fuel=1.0, moisture=0.1, slope=0.0, aspect=0.0):
    f = lambda v: np.full((N, N), v, dtype=np.float32)
    return {"elevation": f(0), "slope": f(slope), "aspect": f(aspect),
            "fuel_load": f(fuel), "fuel_type": f(1), "moisture": f(moisture), "risk_prior": f(0)}


def weather(ws=0.0, wd=270.0, n=400):
    return {"wind_speed": np.full(n, ws), "wind_dir": np.full(n, wd)}


def run(grid, wx, seed=0, scenario=None, ign=(C,), actions_fn=None):
    sim = FireSim(load_config())
    sim.reset(grid, wx, list(ign), seed, scenario)
    while not sim.done():
        sim.step(actions_fn(sim) if actions_fn else [])
    return sim


def burnt_mask(sim):
    return (sim.fire_state == BURNT) | (sim.fire_state == BURNING)


def test_bearing_convention():
    assert bearing(-1, 0) == 0 and bearing(0, 1) == 90 and bearing(1, 0) == 180 and bearing(0, -1) == 270


def test_seed_reproducibility():
    g, w = flat_grid(), weather(8)
    a, b, c = run(g, w, 1), run(g, w, 1), run(g, w, 3)
    assert np.array_equal(a.fire_state, b.fire_state)
    assert not np.array_equal(a.fire_state, c.fire_state)


def test_wind_pushes_fire_downwind():
    # wind blowing FROM the west (270) pushes fire EAST
    east = west = 0
    for s in range(5):
        m = burnt_mask(run(flat_grid(), weather(8, 270), s))
        east += m[:, C[1] + 1:].sum(); west += m[:, :C[1]].sum()
    assert east > west


def test_wind_from_east_pushes_west():
    east = west = 0
    for s in range(5):
        m = burnt_mask(run(flat_grid(), weather(8, 90), s))
        east += m[:, C[1] + 1:].sum(); west += m[:, :C[1]].sum()
    assert west > east


def test_uphill_beats_downhill():
    # aspect 90: slope faces east (downhill = east), so uphill = west
    east = west = 0
    for s in range(5):
        m = burnt_mask(run(flat_grid(slope=20, aspect=90), weather(0), s))
        east += m[:, C[1] + 1:].sum(); west += m[:, :C[1]].sum()
    assert west > east


def test_no_spread_into_zero_fuel():
    g = flat_grid(); g["fuel_load"][:, 40] = 0.0   # zero-fuel wall; cell (r,40) cannot burn
    reached = 0
    for s in range(5):
        m = burnt_mask(run(g, weather(8, 270), s))
        assert m[:, 40:].sum() == 0
        reached += m[:, 35:40].sum()
    assert reached > 50   # fire did reach the wall, so the test is meaningful


def test_no_spread_into_firebreak():
    def wall(sim):
        return [{"unit_id": 0, "cell": (r, 38), "type": "firebreak"} for r in range(N)] if sim.t == 0 else []
    reached = 0
    for s in range(5):
        sim = run(flat_grid(), weather(8, 270), s, actions_fn=wall)
        assert burnt_mask(sim)[:, 38:].sum() == 0
        assert (sim.fire_state[:, 38] == SUPPRESSED).all()
        reached += burnt_mask(sim)[:, 33:38].sum()
    assert reached > 50


def test_higher_moisture_smaller_burn():
    dry = np.mean([burnt_mask(run(flat_grid(moisture=0.05), weather(5), s)).sum() for s in range(8)])
    wet = np.mean([burnt_mask(run(flat_grid(moisture=0.15), weather(5), s)).sum() for s in range(8)])
    assert wet < dry


def test_done_when_nothing_burning():
    cfg = load_config(); cfg["simulation"]["max_steps"] = 5000
    sim = FireSim(cfg); sim.reset(flat_grid(), weather(5, n=5000), [C], 0)
    while not sim.done():
        sim.step([])
    assert sim.done() and (sim.fire_state == BURNING).sum() == 0 and not sim.capped


def test_cap_is_flagged():
    cfg = load_config(); cfg["simulation"]["max_steps"] = 3
    sim = FireSim(cfg); sim.reset(flat_grid(), weather(5), [C], 0)
    while not sim.done():
        sim.step([])
    assert sim.capped


def test_suppress_extinguishes_and_counts():
    sim = FireSim(load_config()); sim.reset(flat_grid(), weather(0), [C], 0)
    st = sim.step([{"unit_id": 0, "cell": C, "type": "suppress"}])
    assert st["burning"] == 0 and sim.n_actions == 1 and sim.first_action_step == 0
    assert sim.fire_state[C] == SUPPRESSED


def test_wind_shift_changes_direction():
    sim = FireSim(load_config())
    sim.reset(flat_grid(), weather(5, 270), [C], 0, {"wind_shift": True, "wind_shift_at": 10, "wind_shift_deg": 90})
    assert sim.current_wind(5)[1] == 270 and sim.current_wind(10)[1] == 0


def test_stub_contract_shapes():
    sim = FireSim(load_config()); st = sim.reset(flat_grid(), weather(), [C], 0)
    assert set(st) == {"fire_state", "step", "burning", "burned"} and st["fire_state"].shape == (N, N)
