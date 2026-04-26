import os
import pandas as pd
from datasets import load_dataset

# 1. Download the dataset from Hugging Face
# This contains ~167k patient summaries specifically for clinical RAG
print("Downloading PMC-Patients dataset...")
dataset = load_dataset("zhengyun21/PMC-Patients", split='train')

# 2. Convert to a Pandas DataFrame
df = dataset.to_pandas()

# 3. Define the filename for your current folder
file_name = "pmc_patients.parquet"

# 4. Save as Parquet with Snappy compression (Optimised for RAG retrieval)
# This format preserves medical data types better than CSV
df.to_parquet(file_name, compression='snappy', engine='pyarrow')

print(f"Success! The dataset is saved in the current folder as: {file_name}")
print(f"Total clinical cases saved: {len(df)}")
