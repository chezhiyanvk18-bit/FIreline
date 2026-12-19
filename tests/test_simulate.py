import numpy as np
from src.config import load_config
from src.simulate import FireSim
from src.preprocess import make_dummy_grid, make_dummy_weather

def _sim():
    cfg = load_config()
    s = FireSim(cfg)
    s.reset(make_dummy_grid(), make_dummy_weather(), [(32, 32)], seed=0)
    return s

def test_stub_runs():
    s = _sim()
    st = s.step([])
    assert st["fire_state"].shape == (64, 64)

# TODO hours 2-3 (remove xfail as implemented):
# same seed identical / different seed differs; east wind burns more east;
# uphill > downhill; no spread into zero-fuel/firebreak; wetter => smaller;
# done() true when nothing burning
