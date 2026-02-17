import os
from src.inference import TextToSpeech

def run_experiment():
    model_dir = "models/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
    output_dir = "output/VoiceDesign"
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(model_dir):
        print(f"Model directory {model_dir} not found.")
        return

    print("Loading VoiceDesign Model...")
    tts = TextToSpeech(os.path.abspath(model_dir))
    tts.load_model()

    # Test Cases: Voice Design Prompts
    experiments = [
        {
            "text": "안녕하세요. 저는 당신이 상상한 목소리입니다.",
            "prompt": "A young Korean woman with a bright and energetic tone.",
            "filename": "bright_woman.wav"
        },
        {
            "text": "안녕하세요. 저는 차분하고 낮은 목소리를 가졌습니다.",
            "prompt": "An old Korean man with a deep and calm voice.",
            "filename": "deep_man.wav"
        },
        {
            "text": "이 목소리는 아주 빠르게 말하는 뉴스 앵커 스타일입니다.",
            "prompt": "A female news anchor speaking fast and professionally.",
            "filename": "news_anchor.wav"
        }
    ]

    for exp in experiments:
        output_path = os.path.join(output_dir, exp["filename"])
        print(f"Generating: {exp['prompt']}")
        tts.generate(
            text=exp["text"],
            output_path=output_path,
            instruct=exp["prompt"], # For VoiceDesign, instruct is the voice description
            language="Korean"
        )

if __name__ == "__main__":
    run_experiment()
