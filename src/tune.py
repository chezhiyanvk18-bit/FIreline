"""Member C: tune the optimised planner on the TUNING seeds only (config evaluation.tune_seeds,
inclusive, default 0-9). Reporting uses different seeds (report_seed_start, default 100+).

Random search, resumable: every sample is appended to results/tuning_log.csv and the best
parameters so far are written to configs/tuned_weights.yaml (loaded by src.config.load_config).

Objective (lower is better, 1.0 = same as baseline), averaged over the tuning scenarios:
    mean(burned_opt / burned_base) + time_weight * mean(containment_opt / containment_base)

Usage:  python -m src.tune --samples 20 --budget 240      # call repeatedly to add samples
"""
import argparse
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src import agents
from src.config import load_config
from src.evaluate import evaluate

TUNE_SCENARIOS = ["steady", "wind_shift", "two_ignite", "high_wind"]
LOG = Path("results/tuning_log.csv")
OUT = Path("configs/tuned_weights.yaml")
TIME_WEIGHT = 0.25


def sample_params(rng, base):
    p = dict(base)
    p.update(w1=rng.uniform(0.2, 2.5), w2=rng.uniform(0.0, 1.5), w3=rng.uniform(0.0, 1.0),
             w4=rng.uniform(0.0, 1.0), w5=rng.uniform(0.0, 0.6), lam=rng.uniform(0.5, 4.0),
             switch_margin=rng.uniform(0.0, 0.4), nms_radius=int(rng.choice([1, 2, 3])),
             predict_ahead=int(rng.choice([1, 2, 3, 5])), preempt_suppress=float(rng.choice([0.0, 1.0])))
    return p


def objective(df_opt, df_base):
    b = df_base.groupby("scenario")[["burned_ha", "containment_min"]].mean()
    o = df_opt.groupby("scenario")[["burned_ha", "containment_min"]].mean()
    burned = (o["burned_ha"] / b["burned_ha"].clip(lower=1e-9)).mean()
    time_ = (o["containment_min"] / b["containment_min"].clip(lower=1e-9)).mean()
    return float(burned + TIME_WEIGHT * time_), float(burned), float(time_)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--budget", type=float, default=240.0, help="stop starting new samples after this many seconds")
    a = ap.parse_args(argv)
    cfg = load_config(use_tuned=False)
    lo, hi = cfg["evaluation"]["tune_seeds"]
    seeds = range(lo, hi + 1)
    t0 = time.time()

    df_all, _ = evaluate(cfg, seeds, TUNE_SCENARIOS, planner=partial(agents.plan, params=agents.planner_params(cfg)))
    df_base = df_all[df_all.strategy == "baseline"]

    log = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame()
    start = len(log)
    rows = []
    for i in range(start, start + a.samples):
        if time.time() - t0 > a.budget:
            break
        params = agents.planner_params(cfg) if i == 0 else sample_params(np.random.default_rng(1234 + i), agents.planner_params(cfg))
        df, _ = evaluate(cfg, seeds, TUNE_SCENARIOS, planner=partial(agents.plan, params=params))
        obj, burned, time_ = objective(df[df.strategy == "optimised"], df_base)
        rows.append({"sample": i, "objective": obj, "burned_ratio": burned, "containment_ratio": time_,
                     **{k: params[k] for k in ("w1", "w2", "w3", "w4", "w5", "lam", "switch_margin",
                                               "nms_radius", "predict_ahead", "preempt_suppress")}})
        print(f"[tune] sample {i}: objective {obj:.3f} (burned x{burned:.2f}, containment x{time_:.2f})", flush=True)
    log = pd.concat([log, pd.DataFrame(rows)], ignore_index=True)
    LOG.parent.mkdir(exist_ok=True)
    log.to_csv(LOG, index=False)
    best = log.loc[log["objective"].idxmin()]
    keys = ["w1", "w2", "w3", "w4", "w5", "lam", "switch_margin", "nms_radius", "predict_ahead", "preempt_suppress"]
    planner = {k: (int(best[k]) if k in ("nms_radius", "predict_ahead") else round(float(best[k]), 4)) for k in keys}
    OUT.write_text(yaml.safe_dump({"objective": round(float(best["objective"]), 4),
                                   "default_objective": round(float(log.loc[0, "objective"]), 4),
                                   "n_samples": int(len(log)), "tuned_on_seeds": [lo, hi],
                                   "tuned_on_scenarios": TUNE_SCENARIOS, "planner": planner}, sort_keys=False))
    print(f"[tune] best objective {best['objective']:.3f} of {len(log)} samples -> {OUT}")


if __name__ == "__main__":
    main()
