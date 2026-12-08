import json
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
MODEL_CONFIGS = json.loads((PACKAGE_DIR / "model_presets.json").read_text(encoding="utf-8"))
for config in MODEL_CONFIGS.values():
    for key in ("mlp_path", "scaler_path"):
        config[key] = str(PACKAGE_DIR / config[key])
