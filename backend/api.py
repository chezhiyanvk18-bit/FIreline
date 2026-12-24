"""API for the React dashboard. Run from repo root: uvicorn backend.api:app --reload"""
import copy, io, os, threading, uuid
from functools import lru_cache
from pathlib import Path
import numpy as np, pandas as pd
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.gzip import GZipMiddleware

os.chdir(Path(__file__).resolve().parent.parent)   # config paths are repo-relative
from pydantic import BaseModel
from src import evaluate as ev, model, preprocess
from src.config import load_config

app = FastAPI(title="FIreline")
app.add_middleware(GZipMiddleware, minimum_size=1000)
CFG = load_config()
GRID, WEATHER, SOURCE = ev.load_inputs(CFG)
grid2d = lambda a: np.round(np.asarray(a, float), 3).tolist()

UPLOADS = {}                 # id -> (grid, weather); kept in memory, lost on restart
LOCK = threading.Lock()

def data_for(dataset):
    if not dataset:
        return GRID, WEATHER
    if dataset not in UPLOADS:
        raise HTTPException(404, "Uploaded data expired. Upload the files again")
    return UPLOADS[dataset]

@lru_cache(maxsize=16)
def run(scenario, seed, units, dataset=""):
    GRID, WEATHER = data_for(dataset)
    ev._BP_CACHE.clear()     # its key ignores the grid, so never reuse across datasets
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
def simulate(scenario: str = "steady", seed: int = Query(101, ge=0), units: int = Query(5, ge=1, le=5), dataset: str = ""):
    if scenario not in CFG["evaluation"]["scenarios"]:
        raise HTTPException(422, "unknown scenario")
    data_for(dataset)
    with LOCK:
        return run(scenario, seed, units, dataset)

@app.get("/api/results")
def results():
    def read(name):
        p = Path("results") / name
        if not p.exists():
            raise HTTPException(404, f"{p} missing: run python -m src.evaluate")
        df = pd.read_csv(p)
        return df.astype(object).where(df.notna(), None).to_dict("records")
    return {"summary": read("summary.csv"), "wilcoxon": read("wilcoxon.csv")}

@lru_cache(maxsize=8)
def model_info(dataset: str = ""):
    GRID, WEATHER = data_for(dataset)
    ip = model.ignition_prob(GRID, WEATHER.iloc[0])
    imp = sorted(zip(model.FEATURES, model._model.feature_importances_), key=lambda x: -x[1])
    return {"ignition_probability": grid2d(ip),
            "importance": [[n, round(float(v) * 100, 1)] for n, v in imp[:5]]}

app.get("/api/model")(model_info)

@app.get("/api/quality")
def quality(dataset: str = ""):
    GRID, WEATHER = data_for(dataset)
    return {"source": "uploaded" if dataset else SOURCE, "weather_rows": len(WEATHER),
            "grid": [{"name": k, "min": float(np.nanmin(v)), "max": float(np.nanmax(v)),
                      "missing": int(np.isnan(v).sum()), "dtype": str(v.dtype), "shape": list(v.shape)}
                     for k, v in GRID.items()],
            "weather": [{"name": c, "min": float(WEATHER[c].min()), "max": float(WEATHER[c].max()),
                         "missing": int(WEATHER[c].isna().sum())} for c in WEATHER.columns]}

class Upload(BaseModel):
    terrain: str
    weather: str

@app.get("/api/template/{name}")
def template(name: str):
    if name == "weather":
        text = WEATHER.to_csv(index=False)
    elif name == "terrain":
        text = pd.DataFrame({k: GRID[k].ravel() for k in preprocess.LAYERS}).to_csv(index=False)
    else:
        raise HTTPException(404, "unknown template")
    return Response(text, media_type="text/csv")

@app.post("/api/upload")
def upload(body: Upload):
    if len(body.terrain) + len(body.weather) > 3_000_000:
        raise HTTPException(413, "Files are too large (3 MB limit)")
    parts = []
    for name, text, load in (("terrain.csv", body.terrain, preprocess.load_terrain_csv),
                             ("weather.csv", body.weather, preprocess.load_weather_csv)):
        tmp = Path(f"/tmp/{uuid.uuid4().hex}.csv") if os.name != "nt" else Path(os.environ["TEMP"]) / f"{uuid.uuid4().hex}.csv"
        try:
            tmp.write_text(text.lstrip("\ufeff"), encoding="utf-8")
            parts.append(load(tmp))
        except Exception as e:
            msg = str(e).replace(tmp.name, name)
            raise HTTPException(422, msg if msg.startswith(name) else f"{name}: {msg}")
        finally:
            tmp.unlink(missing_ok=True)
    grid, weather = parts
    # same vulnerability formula as src.model.build_maps
    raw = model.ignition_prob(grid, weather.iloc[0]) * grid["fuel_load"] * (
        1 + grid["slope"] / float(model.RISK_CONFIG["slope_scale"]))
    grid["risk_prior"] = ((raw - raw.min()) / (raw.max() - raw.min() + 1e-12)).astype(np.float32)
    if ((grid["fuel_load"] >= 0.2) & (grid["moisture"] < CFG["spread"]["m_ext"])).sum() < 3:
        raise HTTPException(422, "terrain.csv: fewer than 3 cells can burn (check fuel_load and moisture)")
    key = uuid.uuid4().hex[:12]
    while len(UPLOADS) >= 5:
        UPLOADS.pop(next(iter(UPLOADS)))
    UPLOADS[key] = (grid, weather)
    return {"dataset": key}

from fastapi.staticfiles import StaticFiles
if Path("frontend/dist").exists():
    app.mount("/", StaticFiles(directory="frontend/dist", html=True))
