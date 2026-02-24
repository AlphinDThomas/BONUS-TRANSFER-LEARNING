import pandas as pd
import os

# Path to your metadata file
metadata_path = "./AUGMENTED_DATASET/metadata.csv"

print(f"Reading {metadata_path}...")

try:
    # 1. Load the file
    df = pd.read_csv(metadata_path)
    
    # 2. Fix the Slashes (Change '\' to '/')
    # This ensures the path is compatible with the datasets library
    df["file_name"] = df["file_name"].astype(str).str.replace("\\", "/", regex=False)
    
    # 3. Ensure text is also string
    df["text"] = df["text"].astype(str)
    
    # 4. Save it back
    df.to_csv(metadata_path, index=False)
    
    print(f"✅ Success! Fixed {len(df)} rows.")
    print(f"Example filename is now: {df.iloc[0]['file_name']}")
    print("You can now run the training script.")

except Exception as e:
    print(f"❌ Error: {e}")