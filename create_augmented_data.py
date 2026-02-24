import os
import soundfile as sf
import numpy as np
import pandas as pd
from datasets import load_dataset
from audiomentations import Compose, AddGaussianNoise, TimeStretch, PitchShift
from tqdm import tqdm

# ==========================================
#  SETTINGS
# ==========================================
OUTPUT_PATH = "./AUGMENTED_DATASET"
DATASET_ID = "abnerh/TORGO-database"
# ==========================================

# Define the "Remixing" effects
augment = Compose([
    AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.010, p=0.5), # Static
    TimeStretch(min_rate=0.85, max_rate=1.15, p=0.5),                  # Speed
    PitchShift(min_semitones=-2, max_semitones=2, p=0.5),              # Pitch
])

def create_augmented_dataset():
    if not os.path.exists(OUTPUT_PATH):
        os.makedirs(OUTPUT_PATH)
        os.makedirs(os.path.join(OUTPUT_PATH, "wavs"))

    print(f"📥 Loading {DATASET_ID} from Hugging Face...")
    dataset = load_dataset(DATASET_ID, split="train")
    
    print("🎯 Filtering for Dysarthric Speech using 'speech_status' column...")
    augmented_data_list = []
    
    print("✨ Starting Augmentation...")
    
    # Iterate with a progress bar
    for i, item in tqdm(enumerate(dataset), total=len(dataset)):
        
        # 1. Check Speech Status (The Fix!)
        # We check if "dys" is in the status string (e.g., "dysarthria" or "dysarthric")
        status = str(item.get("speech_status", "unknown")).lower()
        
        # ONLY process if it is dysarthric
        if "dys" in status:
            try:
                # 2. Get Audio & Text (Updated column names!)
                audio_array = item["audio"]["array"]
                sr = item["audio"]["sampling_rate"]
                
                # The transcript is in the 'transcription' column, not 'text'
                text = item.get("transcription", "")
                
                # Skip empty text
                if not text:
                    continue
                
                # 3. Apply Augmentation
                augmented_audio = augment(samples=audio_array, sample_rate=sr)
                
                # 4. Save to File
                # Unique name: index_aug.wav
                filename = f"aug_{i}.wav"
                save_path = os.path.join(OUTPUT_PATH, "wavs", filename)
                
                sf.write(save_path, augmented_audio, sr)
                
                # 5. Add to Index
                augmented_data_list.append({
                    "file_name": os.path.join("wavs", filename),
                    "text": text
                })
                
            except Exception as e:
                print(f"Skipped sample {i}: {e}")

    # 6. Save the Metadata
    if len(augmented_data_list) > 0:
        df = pd.DataFrame(augmented_data_list)
        metadata_path = os.path.join(OUTPUT_PATH, "metadata.csv")
        df.to_csv(metadata_path, index=False)
        
        print(f"\n✅ DONE! Created {len(df)} augmented samples.")
        print(f"📂 Data saved in: {OUTPUT_PATH}")
    else:
        print("\n❌ Error: No samples matched 'dysarthria'. Checking available statuses...")
        # Debugging aid if it fails again
        unique_statuses = set([str(x['speech_status']) for x in dataset])
        print(f"Found these statuses in the dataset: {unique_statuses}")

if __name__ == "__main__":
    create_augmented_dataset()