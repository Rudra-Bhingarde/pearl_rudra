import pandas as pd
import faiss
import numpy as np
import time

print("loading paraquet file...")
new_chunk = pd.read_parquet('diagnosisdataset/chunk_df.parquet')

print('converting embeddings to numpy...')
embedding_np = np.stack(new_chunk['embeddings'].values).astype('float32')

dimension =embedding_np.shape[1]

print(f"building faiss index (L2 flat) for{len(new_chunk)} vectors...")
index = faiss.IndexFlatL2(dimension)

index.add(embedding_np)

print(f"saving index to diagnoseContext.bin ...")

faiss.write_index(index,'diagnosisdataset/diagnoseContext.bin')

print("build complete")