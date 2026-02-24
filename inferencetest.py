import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from peft import PeftModel, PeftConfig
import librosa
import os
import numpy as np

# ==========================================
#  SETTINGS
# ==========================================
# Point this to your NEW folder
ADAPTER_PATH = "./whisper-lora-universal"
# ==========================================

def load_model():
    print(f"🔄 Loading Universal Model from {ADAPTER_PATH}...")
    
    # 1. Load the Adapter Configuration
    try:
        peft_config = PeftConfig.from_pretrained(ADAPTER_PATH)
    except Exception as e:
        print(f"❌ Error: Could not load config. Make sure '{ADAPTER_PATH}' exists.")
        print("Did you finish training successfully?")
        return None, None, None

    # 2. Load Processor
    processor = WhisperProcessor.from_pretrained(peft_config.base_model_name_or_path)

    # 3. Load Base Model
    base_model = WhisperForConditionalGeneration.from_pretrained(peft_config.base_model_name_or_path)

    # 4. Attach Your New Adapters
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    model.eval() # Set to evaluation mode

    # 5. Move to GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    
    print(f"✅ Model Loaded successfully on {device}!")
    return model, processor, device

def transcribe_file(model, processor, device, file_path):
    print(f"🎧 Listening to: {os.path.basename(file_path)}...")
    
    try:
        # Load audio and force it to 16kHz (Whisper's requirement)
        audio_array, _ = librosa.load(file_path, sr=16000)
        
        # Convert to inputs
        inputs = processor(audio_array, sampling_rate=16000, return_tensors="pt")
        input_features = inputs.input_features.to(device)
        
        # Generate Transcription
        with torch.no_grad():
            generated_ids = model.generate(input_features)
        
        # Decode numbers back to text
        transcription = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return transcription

    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == "__main__":
    # Initialize
    model, processor, device = load_model()
    
    if model:
        print("\n--- 🎤 UNIVERSAL DYSARTHRIC SPEECH RECOGNITION 🎤 ---")
        print("Paste the path to a .wav file to test it (or type 'exit' to quit)")
        
        while True:
            user_input = input("\n📁 Enter Audio File Path: ").strip()
            
            # Remove quotes if user copied as path
            user_input = user_input.replace('"', '').replace("'", "")
            
            if user_input.lower() in ["exit", "quit", "q"]:
                break
            
            if not os.path.exists(user_input):
                print("❌ File not found! Check the path and try again.")
                continue
            
            # Run Inference
            result = transcribe_file(model, processor, device, user_input)
            
            print("-" * 40)
            print(f"📝 TRANSCRIPTION:  {result}")
            print("-" * 40)