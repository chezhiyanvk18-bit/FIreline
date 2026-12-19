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
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.simulate import FireSim
from src import agents
from src.preprocess import make_dummy_grid, make_dummy_weather

COLUMNS = ["seed", "strategy", "scenario", "burned_ha", "containment_min",
           "resources", "travel_m", "response_min", "capped"]
METRICS = ["burned_ha", "containment_min", "resources", "travel_m", "response_min"]
STRATEGIES = ["baseline", "optimised"]


def load_inputs(cfg):
    p = cfg["paths"]
    if Path(p["grid"]).exists() and Path(p["weather"]).exists():
        z = np.load(p["grid"])
        return {k: z[k] for k in z.files}, pd.read_csv(p["weather"]), "real"
    return make_dummy_grid(), make_dummy_weather(), "dummy"


def initial_conditions(grid, seed, n_ignitions):
    """Identical for both strategies of a seed: ignition cells depend only on the seed."""
    rng = np.random.default_rng(10_000 + seed)
    rs, cs = np.nonzero(grid["fuel_load"] > 0)
    idx = rng.choice(len(rs), size=n_ignitions, replace=False)
    return [(int(rs[i]), int(cs[i])) for i in idx]


def make_units(cfg, seed):
    u, n = cfg["units"], cfg["grid"]["size"]
    return [agents.Unit(id=i, pos=(0, int((i + 0.5) * n / u["n_units"])),
                        speed=u["speed_cells_per_step"], capacity=u["capacity"], cooldown_left=0)
            for i in range(u["n_units"])]


def run_one(cfg, grid, weather, seed, strategy, scenario_name, planner=None):
    planner = planner or agents.plan
    sc_cfg = cfg["evaluation"]["scenarios"][scenario_name]
    scenario = {"wind_shift": sc_cfg["wind_shift"], "wind_scale": sc_cfg["wind_scale"],
                "moisture_scale": sc_cfg["dry_scale"]}
    ignitions = initial_conditions(grid, seed, sc_cfg["n_ignitions"])
    sim = FireSim(cfg)
    state = sim.reset(grid, weather, ignitions, seed, scenario)
    units = make_units(cfg, seed)
    risk = grid["risk_prior"]
    travel_cells = 0
    while not sim.done():
        actions = planner(state, units, risk, strategy) or []
        by_id = {u.id: u for u in units}
        for a in actions:                       # skeleton movement model: unit relocates to target cell
            u = by_id.get(a["unit_id"])         # Member C can refine (speed, cooldown, capacity)
            if u is not None:
                r, c = a["cell"]
                travel_cells += max(abs(r - u.pos[0]), abs(c - u.pos[1]))
                u.pos = (r, c)
        state = sim.step(actions)
    sm = cfg["grid"]["step_min"]
    resp = np.nan if sim.first_action_step is None else (sim.first_action_step - sim.ignition_step) * sm
    return {"seed": seed, "strategy": strategy, "scenario": scenario_name,
            "burned_ha": state["burned"], "containment_min": sim.t * sm,
            "resources": sim.n_actions, "travel_m": travel_cells * cfg["grid"]["cell_m"],
            "response_min": resp, "capped": int(sim.capped)}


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
