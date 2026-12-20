#!/usr/bin/env bash
set -euo pipefail
pip install -r requirements.txt
python -m src.preprocess
python -m src.model
pytest -q
python -m src.evaluate
# python -m src.make_figures   # Member D
echo "Done: see results/metrics.csv"
