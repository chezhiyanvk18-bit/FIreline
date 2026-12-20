from pathlib import Path
import yaml

TUNED_PATH = Path("configs/tuned_weights.yaml")


def load_config(path="configs/config.yaml", use_tuned=True):
    """Load configs/config.yaml; weights tuned by src/tune.py (configs/tuned_weights.yaml)
    override the 'planner' section unless use_tuned=False."""
    cfg = yaml.safe_load(Path(path).read_text())
    tuned = Path(path).parent / TUNED_PATH.name
    if use_tuned and tuned.exists():
        cfg.setdefault("planner", {}).update((yaml.safe_load(tuned.read_text()) or {}).get("planner", {}))
    return cfg
