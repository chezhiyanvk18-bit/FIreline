import numpy as np
from src.config import load_config
from src.evaluate import evaluate, COLUMNS, paired_wilcoxon, summarise, bootstrap_ci

def cfg_small():
    cfg = load_config(); cfg["simulation"]["max_steps"] = 60
    return cfg

def test_noop_planner_pairs_identically_and_schema(tmp_path):
    noop = lambda state, units, risk, strategy: []
    df, _ = evaluate(cfg_small(), range(3), ["steady", "two_ignite"], planner=noop, out_dir=tmp_path)
    assert list(df.columns) == COLUMNS and len(df) == 3 * 2 * 2
    for _, g in df.groupby(["scenario", "seed"]):          # same conditions -> same result with no-op planner
        assert g["burned_ha"].nunique() == 1
    assert (tmp_path / "metrics.csv").exists() and (tmp_path / "summary.csv").exists()
    assert (tmp_path / "wilcoxon.csv").exists()

def test_toy_planner_reduces_burn_and_counts_resources():
    def toy(state, units, risk, strategy):
        if strategy == "baseline" or state["step"] != 0:
            return []
        rr, cc = np.nonzero(state["fire_state"] == 1)
        return [{"unit_id": 0, "cell": (int(rr[0]), int(cc[0])), "type": "suppress"}]
    df, _ = evaluate(cfg_small(), range(4), ["steady"], planner=toy)
    b, o = df[df.strategy == "baseline"], df[df.strategy == "optimised"]
    assert (o.burned_ha.values <= b.burned_ha.values).all() and o.burned_ha.mean() < b.burned_ha.mean()
    assert (o.resources == 1).all() and (b.resources == 0).all()
    assert (o.response_min == 0).all() and b.response_min.isna().all()
    w = paired_wilcoxon(df); assert len(w) == 1 and w.loc[0, "mean_reduction_ha"] > 0

def test_bootstrap_ci_brackets_mean():
    m, lo, hi = bootstrap_ci(np.arange(30.0)); assert lo <= m <= hi
