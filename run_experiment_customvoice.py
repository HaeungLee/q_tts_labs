import os
from src.inference import TextToSpeech

def run_experiment():
    model_dir = "models/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    output_dir = "output/CustomVoice"
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(model_dir):
        print(f"Model directory {model_dir} not found.")
        return

    print("Loading CustomVoice Model...")
    tts = TextToSpeech(os.path.abspath(model_dir))
    tts.load_model()

    # Test Cases: Detailed Emotion Control (Same text, different instructions)
    # Using natural language instructions in Korean for better control
    base_text = "안녕하세요 정미원씨"
    
    experiments = [
        {
            "text": base_text,
            "speaker": "Sohee",
            "instruct": "매우 밝고 신나게, 말끝을 살짝 올려서 웃는 느낌으로 말해줘.",
            "filename": "sohee_detailed_happy.wav"
        },
        {
            "text": base_text,
            "speaker": "Sohee",
            "instruct": "아주 슬프고 눈물이 맺힌 목소리로, 숨을 조금 떨면서 천천히 말해줘.",
            "filename": "sohee_detailed_sad.wav"
        },
        {
            "text": base_text,
            "speaker": "Sohee",
            "instruct": "아주 작은 소리로, 바로 옆에서 속삭이듯이 말해줘. 공기 섞인 숨소리를 조금 포함해줘.",
            "filename": "sohee_detailed_whisper.wav"
        },
        {
            "text": base_text,
            "speaker": "Sohee",
            "instruct": "정말 화가 난 톤으로, 억양을 강하게 주고 빠르게 쏘아붙이듯 말해줘.",
            "filename": "sohee_detailed_angry.wav"
        },
        {
            "text": base_text,
            "speaker": "Sohee",
            "instruct": "차분하고 낮은 톤으로 또박또박, 감정은 절제해서 말해줘.",
            "filename": "sohee_detailed_calm.wav"
        }
    ]

    for exp in experiments:
        output_path = os.path.join(output_dir, exp["filename"])
        print(f"Generating: {exp['speaker']} - {exp['instruct']}")
        tts.generate(
            text=exp["text"],
            output_path=output_path,
            speaker=exp["speaker"],
            instruct=exp["instruct"],
            language="Korean"
        )

if __name__ == "__main__":
    run_experiment()
