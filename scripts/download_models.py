import os
from huggingface_hub import snapshot_download

# Define models to download
MODELS = [
    "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    "Qwen/Qwen3-TTS-Tokenizer-12Hz"
]

# Base directory for models
BASE_DIR = os.path.join(os.getcwd(), "models")
os.makedirs(BASE_DIR, exist_ok=True)

def download_models():
    print(f"Starting download of {len(MODELS)} models to {BASE_DIR}...")
    
    for model_id in MODELS:
        print(f"\nDownloading {model_id}...")
        try:
            # Create a specific directory for each model to keep it organized
            model_name = model_id.split("/")[-1]
            local_dir = os.path.join(BASE_DIR, model_name)
            
            snapshot_download(
                repo_id=model_id,
                local_dir=local_dir,
                local_dir_use_symlinks=False  # Avoid symlink issues on Windows
            )
            print(f"Successfully downloaded {model_id} to {local_dir}")
        except Exception as e:
            print(f"Failed to download {model_id}: {e}")

if __name__ == "__main__":
    download_models()
