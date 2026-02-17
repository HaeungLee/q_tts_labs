import json
import os

model_dir = "models/Qwen3-TTS-12Hz-1.7B-CustomVoice"
config_path = os.path.join(model_dir, "config.json")

if os.path.exists(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    print(json.dumps(config, indent=2))
else:
    print(f"Config file not found at {config_path}")
