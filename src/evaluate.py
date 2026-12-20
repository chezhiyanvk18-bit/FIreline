"""Lead: paired baseline-vs-optimised evaluation harness.

METRICS (defined once, here)
  burned_ha        cells in state 1 or 2 at the end (1 cell = 1 ha)
  containment_min  step at which burning hits zero * step_min; if the step cap is hit,
                   the cap is reported and capped=1
  resources        total suppression/firebreak actions applied
  travel_m         sum over units of cells moved * 100 m
  response_min     (first action step - ignition step) * step_min; NaN if no action
Rows: one per (scenario, seed, strategy) -> results/metrics.csv
Summary: mean + bootstrap 95% CI -> results/summary.csv ; paired Wilcoxon on burned_ha -> results/wilcoxon.csv

Usage:  python -m src.evaluate [--seeds 30] [--start 100] [--scenarios steady,wind_shift]
Seeds 0-9 are for tuning the planner; report on seeds 100+ (default --start 100).
"""
import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.simulate import FireSim
from src import agents
from src.dummy_data import make_dummy_grid, make_dummy_weather
from src.model import burn_probability

COLUMNS = ["seed", "strategy", "scenario", "burned_ha", "containment_min",
           "resources", "travel_m", "response_min", "capped"]
METRICS = ["burned_ha", "containment_min", "resources", "travel_m", "response_min"]
STRATEGIES = ["baseline", "optimised"]


def load_inputs(cfg):
    p = cfg["paths"]
    if Path(p["grid"]).exists() and Path(p["weather"]).exists():
        z = np.load(p["grid"])
        grid = {k: z[k] for k in z.files}
        if Path(p["risk_prior"]).exists():          # Member B's vulnerability map (src.model)
            grid["risk_prior"] = np.load(p["risk_prior"]).astype(np.float32)
        return grid, pd.read_csv(p["weather"]), "real"
    return make_dummy_grid(), make_dummy_weather(), "dummy"


MIN_IGNITION_FUEL = 0.2


def initial_conditions(grid, seed, n_ignitions, m_ext=1.0):
    """Identical for both strategies of a seed: ignition cells depend only on the seed.
    Ignitions are placed on cells that can actually carry fire (fuel_load >= 0.2 and
    moisture below the extinction moisture); a fire started on bare or soaked ground dies
    in one step and is not a containment scenario."""
    rng = np.random.default_rng(10_000 + seed)
    ok = (np.asarray(grid["fuel_load"]) >= MIN_IGNITION_FUEL) & (np.asarray(grid["moisture"]) < m_ext)
    if ok.sum() < n_ignitions:
        ok = np.asarray(grid["fuel_load"]) > 0
    rs, cs = np.nonzero(ok)
    idx = rng.choice(len(rs), size=n_ignitions, replace=False)
    return [(int(rs[i]), int(cs[i])) for i in idx]


def make_units(cfg, seed=None):
    """Member C's units (speed/capacity/cooldown enforced inside agents.plan)."""
    return agents.make_units(cfg)


_BP_CACHE = {}


def build_risk_map(cfg, grid, weather, ignitions, seed, scenario):
    """Everything the planner may know: Member B's predictions (burn probability from a
    no-suppression Monte Carlo forecast, vulnerability prior) plus static terrain.
    The forecast ignores any wind shift, so the planner must adapt to it on the fly.
    Baseline and optimised share it (cached), so both see identical information."""
    bp_cfg = cfg.get("burn_probability", {})
    forecast = {k: scenario[k] for k in ("wind_scale", "moisture_scale") if k in scenario}
    key = (seed, tuple(map(tuple, ignitions)), tuple(sorted(forecast.items())),
           bp_cfg.get("n_runs", 30), bp_cfg.get("horizon_steps", 60))
    if key not in _BP_CACHE:
        _BP_CACHE[key] = burn_probability(
            grid, weather, ignitions, int(bp_cfg.get("n_runs", 30)), cfg=cfg,
            seed_base=int(bp_cfg.get("seed_base", 100000)) + 1000 * seed,
            horizon=int(bp_cfg.get("horizon_steps", 60)), scenario=forecast)
    clip = cfg["spread"].get("slope_clip_deg", 45.0)
    return {"burn_probability": _BP_CACHE[key],
            "risk_prior": np.asarray(grid["risk_prior"], dtype=float),
            "fuel": np.asarray(grid["fuel_load"], dtype=float),
            "slope": np.clip(np.asarray(grid["slope"], dtype=float) / clip, 0.0, 1.0)}


def run_one(cfg, grid, weather, seed, strategy, scenario_name, planner=None, record=False):
    planner = planner or partial(agents.plan, params=agents.planner_params(cfg))
    sc_cfg = cfg["evaluation"]["scenarios"][scenario_name]
    scenario = {"wind_shift": sc_cfg["wind_shift"], "wind_scale": sc_cfg["wind_scale"],
                "moisture_scale": sc_cfg["dry_scale"]}
    ignitions = initial_conditions(grid, seed, sc_cfg["n_ignitions"], cfg["spread"]["m_ext"])
    sim = FireSim(cfg)
    state = sim.reset(grid, weather, ignitions, seed, scenario)
    units = make_units(cfg, seed)
    risk = build_risk_map(cfg, grid, weather, ignitions, seed, scenario)
    history = [state["fire_state"]] if record else None
    while not sim.done():
        actions = planner(state, units, risk, strategy) or []
        state = sim.step(actions)
        if record:
            history.append(state["fire_state"])
    sm = cfg["grid"]["step_min"]
    resp = np.nan if sim.first_action_step is None else (sim.first_action_step - sim.ignition_step) * sm
    travel_cells = sum(getattr(u, "total_distance", 0.0) for u in units)
    row = {"seed": seed, "strategy": strategy, "scenario": scenario_name,
           "burned_ha": state["burned"], "containment_min": sim.t * sm,
           "resources": sim.n_actions, "travel_m": travel_cells * cfg["grid"]["cell_m"],
           "response_min": resp, "capped": int(sim.capped)}
    if record:
        row["_history"] = np.array(history)
        row["_paths"] = agents.get_paths(units)
        row["_ignitions"] = ignitions
    return row


def bootstrap_ci(x, n=2000, seed=0, alpha=0.05):
    x = np.asarray(x, dtype=float); x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return x.mean(), np.quantile(means, alpha / 2), np.quantile(means, 1 - alpha / 2)


def summarise(df, n_boot=2000):
    rows = []
    for (sc, st), g in df.groupby(["scenario", "strategy"]):
        for m in METRICS:
            mean, lo, hi = bootstrap_ci(g[m], n_boot)
            rows.append({"scenario": sc, "strategy": st, "metric": m, "n": g[m].notna().sum(),
                         "mean": mean, "ci95_low": lo, "ci95_high": hi})
    return pd.DataFrame(rows)


def paired_wilcoxon(df):
    from scipy.stats import wilcoxon
    rows = []
    for sc, g in df.groupby("scenario"):
        p = g.pivot(index="seed", columns="strategy", values="burned_ha").dropna()
        if not set(STRATEGIES) <= set(p.columns):
            continue
        d = p["baseline"] - p["optimised"]
        try:
            stat, pval = wilcoxon(p["baseline"], p["optimised"])
        except ValueError:                      # all differences zero
            stat, pval = np.nan, np.nan
        rows.append({"scenario": sc, "n_pairs": len(p), "mean_burned_baseline": p["baseline"].mean(),
                     "mean_burned_optimised": p["optimised"].mean(),
                     "mean_reduction_ha": d.mean(), "wilcoxon_stat": stat, "p_value": pval})
    return pd.DataFrame(rows)


def evaluate(cfg, seeds, scenarios, planner=None, out_dir=None):
    grid, weather, source = load_inputs(cfg)
    rows = [run_one(cfg, grid, weather, s, st, sc, planner)
            for sc in scenarios for s in seeds for st in STRATEGIES]
    df = pd.DataFrame(rows, columns=COLUMNS)
    if out_dir is not None:
        out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "metrics.csv", index=False)
        summarise(df, cfg["evaluation"]["bootstrap_n"]).to_csv(out / "summary.csv", index=False)
        paired_wilcoxon(df).to_csv(out / "wilcoxon.csv", index=False)
    return df, source


def main(argv=None):
    ap = argparse.ArgumentParser()
    cfg = load_config()
    ev = cfg["evaluation"]
    ap.add_argument("--seeds", type=int, default=ev["n_seeds"])
    ap.add_argument("--start", type=int, default=ev["report_seed_start"])
    ap.add_argument("--scenarios", default=",".join(ev["scenarios"]))
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    seeds = range(a.start, a.start + a.seeds)
    df, source = evaluate(cfg, seeds, a.scenarios.split(","), out_dir=a.out)
    print(f"[evaluate] data={source} rows={len(df)} -> {a.out}/metrics.csv, summary.csv, wilcoxon.csv")
    if source == "dummy":
        print("[evaluate] WARNING: dummy data - numbers are not meaningful until real grid.npz arrives")


if __name__ == "__main__":
    main()
