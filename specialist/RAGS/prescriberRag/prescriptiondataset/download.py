import os
import pandas as pd
from glob import glob

def convert_to_parquet_english_only():
    # 1. Get the absolute path of the directory where THIS script is saved
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 2. Path pattern: specifically look for .jsonl files INSIDE a 'US' folder
    # This ignores 'Mainland', 'Taiwan', etc.
    search_path = os.path.join(base_dir, "archive", "**", "US", "**", "*.jsonl")
    
    print(f"Searching specifically for English (US) files in: {search_path}")
    
    jsonl_files = glob(search_path, recursive=True)

    if not jsonl_files:
        # Fallback: if the US folder is nested differently, search for files with 'US' in the name
        search_path_fallback = os.path.join(base_dir, "archive", "**", "*US*.jsonl")
        jsonl_files = glob(search_path_fallback, recursive=True)

    if not jsonl_files:
        print("\n[!] ERROR: No English (US) .jsonl files found.")
        return

    print(f"Found {len(jsonl_files)} English files. Starting conversion...")

    all_dfs = []
    for f in jsonl_files:
        print(f" - Loading English data from: {os.path.basename(f)}")
        try:
            temp_df = pd.read_json(f, lines=True)
            # Ensure we are only taking rows that have English content
            # (In MedQA, 'US' files are English by default)
            all_dfs.append(temp_df)
        except Exception as e:
            print(f"   Skip {f}: {e}")

    # 3. Save to Parquet
    if all_dfs:
        final_df = pd.concat(all_dfs, ignore_index=True)
        
        # Parquet compatibility for dictionaries
        if 'options' in final_df.columns:
            final_df['options'] = final_df['options'].astype(str)

        output_file = "prescriptions.parquet"
        final_df.to_parquet(output_file, compression=None, index=False)
        
        print(f"\n--- SUCCESS ---")
        print(f"Saved {len(final_df)} English records to: {output_file}")
    else:
        print("No English data was loaded.")

if __name__ == "__main__":
    convert_to_parquet_english_only()