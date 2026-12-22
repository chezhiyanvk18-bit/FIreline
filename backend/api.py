"""API for the React dashboard. Run from repo root: uvicorn backend.api:app --reload"""
import copy, os
from functools import lru_cache
from pathlib import Path
import numpy as np, pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.gzip import GZipMiddleware

os.chdir(Path(__file__).resolve().parent.parent)   # config paths are repo-relative
from src import evaluate as ev, model
from src.config import load_config

app = FastAPI(title="FIreline")
app.add_middleware(GZipMiddleware, minimum_size=1000)
CFG = load_config()
GRID, WEATHER, SOURCE = ev.load_inputs(CFG)
grid2d = lambda a: np.round(np.asarray(a, float), 3).tolist()

@lru_cache(maxsize=16)
def run(scenario, seed, units):
    cfg = copy.deepcopy(CFG)
    cfg["units"]["n_units"] = units
    out = {"runs": {}}
    for s in ev.STRATEGIES:
        row = ev.run_one(cfg, GRID, WEATHER, seed, s, scenario, record=True)
        hist, paths, ign = row.pop("_history"), row.pop("_paths"), row.pop("_ignitions")
        out["runs"][s] = {
            "frames": ["".join(map(str, f.ravel().tolist())) for f in hist],
            "paths": [paths[i] for i in sorted(paths)],
            "metrics": {k: (None if pd.isna(v) else v.item() if hasattr(v, "item") else v)
                        for k, v in row.items()}}
    sc = cfg["evaluation"]["scenarios"][scenario]
    sim = ev.FireSim(cfg)
    sim.reset(GRID, WEATHER, ign, seed, {"wind_shift": sc["wind_shift"], "wind_scale": sc["wind_scale"],
                                         "moisture_scale": sc["dry_scale"]})
    weather = []
    for t in range(max(len(r["frames"]) for r in out["runs"].values())):
        ws, wd = sim.current_wind(t)
        row = WEATHER.iloc[min(t, len(WEATHER) - 1)]
        weather.append({"wind_speed": ws, "wind_dir": wd, "temp_c": float(row.temp_c),
                        "humidity_pct": float(row.humidity_pct)})
    risk = ev.build_risk_map(cfg, GRID, WEATHER, ign, seed,
                             {"wind_scale": sc["wind_scale"], "moisture_scale": sc["dry_scale"]})
    return {**out, "weather": weather, "fuel": grid2d(GRID["fuel_load"]),
            "risk_prior": grid2d(risk["risk_prior"]), "burn_probability": grid2d(risk["burn_probability"])}

@app.get("/api/simulate")
def simulate(scenario: str = "steady", seed: int = Query(101, ge=0), units: int = Query(5, ge=1, le=5)):
    if scenario not in CFG["evaluation"]["scenarios"]:
        raise HTTPException(422, "unknown scenario")
    return run(scenario, seed, units)

@app.get("/api/results")
def results():
    def read(name):
        p = Path("results") / name
        if not p.exists():
            raise HTTPException(404, f"{p} missing: run python -m src.evaluate")
        df = pd.read_csv(p)
        return df.astype(object).where(df.notna(), None).to_dict("records")
    return {"summary": read("summary.csv"), "wilcoxon": read("wilcoxon.csv")}

@lru_cache(maxsize=1)
def model_info():
    ip = model.ignition_prob(GRID, WEATHER.iloc[0])
    imp = sorted(zip(model.FEATURES, model._model.feature_importances_), key=lambda x: -x[1])
    return {"ignition_probability": grid2d(ip),
            "importance": [[n, round(float(v) * 100, 1)] for n, v in imp[:5]]}

app.get("/api/model")(model_info)

@app.get("/api/quality")
def quality():
    return {"source": SOURCE, "weather_rows": len(WEATHER),
            "grid": [{"name": k, "min": float(np.nanmin(v)), "max": float(np.nanmax(v)),
                      "missing": int(np.isnan(v).sum()), "dtype": str(v.dtype), "shape": list(v.shape)}
                     for k, v in GRID.items()],
            "weather": [{"name": c, "min": float(WEATHER[c].min()), "max": float(WEATHER[c].max()),
                         "missing": int(WEATHER[c].isna().sum())} for c in WEATHER.columns]}

from fastapi.staticfiles import StaticFiles
if Path("frontend/dist").exists():
    app.mount("/", StaticFiles(directory="frontend/dist", html=True))
