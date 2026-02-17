import os
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

# Suppress warnings
import warnings
warnings.filterwarnings("ignore")
import re

def normalize_korean_text(text):
    # Enhanced normalization for Korean text
    # 1. Phone numbers: 010-1234-5678 -> 공일공 일이삼사 오육칠팔
    # 2. Replaces hyphens with spaces for better TTS rhythm
    
    # Phone number pattern: 2-3 digits - 3-4 digits - 4 digits
    phone_pattern = re.compile(r'(\d{2,3})-(\d{3,4})-(\d{4})')
    
    def num_to_kor(num_str):
        # Map digits to Korean pronunciation (Sino-Korean)
        kor_map = {
            '0': '공', '1': '일', '2': '이', '3': '삼', '4': '사',
            '5': '오', '6': '육', '7': '칠', '8': '팔', '9': '구'
        }
        return ''.join([kor_map.get(d, d) for d in num_str])

    def replace_phone(match):
        p1, p2, p3 = match.groups()
        return f"{num_to_kor(p1)} {num_to_kor(p2)} {num_to_kor(p3)}"

    text = phone_pattern.sub(replace_phone, text)
    
    # General hyphen replacement
    text = text.replace('-', ' ')
    
    return text


class TextToSpeech:
    def __init__(self, model_path, device="cuda:0" if torch.cuda.is_available() else "cpu"):
        self.model_path = model_path
        self.device = device
        self.model = None
        
    def load_model(self):
        print(f"Loading model from {self.model_path} to {self.device}...")
        try:
            # On Windows, flash_attention_2 might be hard to get, default to sdpa if cuda available
            attn_impl = "sdpa" if "cuda" in self.device else "eager"
            
            self.model = Qwen3TTSModel.from_pretrained(
                self.model_path, 
                device_map=self.device, 
                dtype=torch.bfloat16 if "cuda" in self.device else torch.float32,
                attn_implementation=attn_impl
            )
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise

    def generate(self, text, output_path, voice_prompt_path=None, speaker="Sohee", language="Korean", instruct=None, ref_text=None):
        text = normalize_korean_text(text)
        print(f"Generating audio for: '{text}' (Speaker: {speaker}, Lang: {language})")
        
        try:
            # Dispatch based on model type
            model_type = getattr(self.model.model, "tts_model_type", None)
            
            # Check if model supports custom voice generation (for CustomVoice model)
            if model_type == "custom_voice":
                wavs, sr = self.model.generate_custom_voice(
                    text=text,
                    language=language,
                    speaker=speaker,
                    instruct=instruct
                )
            # Check if model supports voice design (for VoiceDesign model)
            elif model_type == "voice_design":
                 wavs, sr = self.model.generate_voice_design(
                    text=text,
                    language=language,
                    instruct=instruct or "Normal tone"
                )
            # Fallback or Base model usage (Voice Clone)
            elif hasattr(self.model, "generate_voice_clone") and voice_prompt_path:
                 wavs, sr = self.model.generate_voice_clone(
                    text=text,
                    language=language,
                    ref_audio=voice_prompt_path,
                    ref_text=ref_text or "Reference text if available" 
                )
            else:
                # Mock if specialized methods missing or mismatched model
                print("Warning: Model method not found or missing inputs. Using mock generation.")
                import numpy as np
                sr = 16000
                wavs = [np.zeros(sr * 2)]

            # Save audio
            # wavs is a list of audio arrays
            if len(wavs) > 0:
                sf.write(output_path, wavs[0], sr)
                print(f"Saved audio to {output_path}")
            else:
                print("No audio generated.")
            
        except Exception as e:
            print(f"Generation failed: {e}")
            raise

if __name__ == "__main__":
    # Test execution
    model_dir = "models/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    if os.path.exists(model_dir):
        tts = TextToSpeech(os.path.abspath(model_dir))
        # tts.load_model()
    else:
        print(f"Model directory {model_dir} does not exist.")
