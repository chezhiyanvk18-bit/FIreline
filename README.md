# The Fireline - OOTY HACKS 2026, Mission 01
Probabilistic cellular-automaton wildfire simulator (Rothermel-informed, calibrated to the provided data) with baseline vs optimised containment planning.

## Quick start
    ./run_all.sh
    python -m src.model      # risk_prior.npy, burn_probability.npy, results/figures
    python -m src.tune       # re-tune planner on seeds 0-9 (slow, resumable)
    streamlit run app.py

## Status
Integrated: simulator, Member B (data, ignition model, risk/burn-probability maps), Member C (units, baseline + optimised planners, tuning). Results and honest caveats: docs/assumptions.md.

## Layout
See docs/data_contract.md.

## Assumptions and Limitations
(TODO hour 10.5-12: simplified fuel model, 8-neighbour CA, no crown fire, calibrated not validated.)

## Dashboard (React + Python API)
From the repo root, in two terminals:

    pip install -r requirements.txt && uvicorn backend.api:app --port 8000
    cd frontend && npm install && npm run dev      # http://localhost:5173

Supabase reporting is optional: copy frontend/.env.example to frontend/.env.local.
