import pandas as pd
import os

# Paths
csv_path = "./AUGMENTED_DATASET/metadata.csv"
jsonl_path = "./AUGMENTED_DATASET/metadata.jsonl"

print(f"Reading {csv_path}...")

try:
    # 1. Load the CSV
    df = pd.read_csv(csv_path)
    
    # 2. Force Slashes (Just to be double sure)
    df["file_name"] = df["file_name"].astype(str).str.replace("\\", "/", regex=False)
    
    # 3. Save as JSON Lines (JSONL)
    # This format is much safer for Windows machines
    df.to_json(jsonl_path, orient="records", lines=True, force_ascii=False)
    
    print(f"✅ Success! Created {jsonl_path}")
    
    # 4. Remove the CSV so the trainer is FORCED to use the JSONL
    os.remove(csv_path)
    print("🗑️  Deleted old metadata.csv to clear the cache path.")
    print("You are ready to train.")

except Exception as e:
    print(f"❌ Error: {e}")