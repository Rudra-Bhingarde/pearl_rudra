import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

print("Initializing Pearl Global Assets...")
Diagnosis_Model = SentenceTransformer('all-MiniLM-L6-v2', device='cuda')
Diagnosis_Index = faiss.read_index('specialist/RAGS/diagnosticianRag/diagnosisdataset/diagnoseContext.bin')
Diagnosis_chunk = pd.read_parquet('specialist/RAGS/diagnosticianRag/diagnosisdataset/chunk_df.parquet')
print("completed the initializing of Assets.")

def diagnosisQueryContextRag(query,k=10):
    """
    Internally encodes the query, searches the pre-loaded .bin index,
    and returns a single formatted context string for the LLM.
    """

    query_vector = Diagnosis_Model.encode([query]).astype('float32')

    distances, indices = Diagnosis_Index.search(query_vector,k)
    context_outputs = []

    for i in range(len(indices[0])):
        idx = indices[0][i]
        row = Diagnosis_chunk.iloc[idx]
        meta = row['metadata']
        age = meta.get('age','Unknown')
        gender = meta.get('gender','Unknown')

        block = f"[Source: {i+1} | Age: {age} | Gender: {gender}]\n{row['text']}"

        context_outputs.append(block)
    return "\n\n".join(context_outputs)