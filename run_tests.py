import json
import os
import time
from src.inference import TextToSpeech

def run_tests():
    # Load test sentences
    with open("data/test_sentences.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    # Initialize TTS (path will be adjusted after download)
    model_path = os.path.join("models", "Qwen3-TTS-12Hz-1.7B-CustomVoice") # Adjust based on actual download structure
    
    if not os.path.exists(model_path):
        print(f"Model path not found: {model_path}")
        print("Please wait for download to complete or check paths.")
        return

    try:
        tts = TextToSpeech(model_path)
        tts.load_model()
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)

    # Run inference
    for category, sentences in data.items():
        print(f"\nTesting Category {category}...")
        category_dir = os.path.join(output_dir, category)
        os.makedirs(category_dir, exist_ok=True)
        
        for i, text in enumerate(sentences):
            start_time = time.time()
            output_file = os.path.join(category_dir, f"{category}_{i+1}.wav")
            
            try:
                # TODO: Add voice prompt if needed for specific categories
                tts.generate(text, output_file)
                
                elapsed = time.time() - start_time
                print(f"[{category}-{i+1}] Generated in {elapsed:.2f}s: {text[:30]}...")
            except Exception as e:
                print(f"[{category}-{i+1}] Failed: {e}")

if __name__ == "__main__":
    run_tests()
