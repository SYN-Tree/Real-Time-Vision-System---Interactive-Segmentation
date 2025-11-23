# src/model_check.py
from pathlib import Path
import download_models as dm

MODELS_DIR = Path(__file__).parents[1] / "models"

def missing_models():
    misses = []
    for name in dm.MODELS.keys():
        if not (MODELS_DIR / name).exists():
            misses.append(name)
    return misses
