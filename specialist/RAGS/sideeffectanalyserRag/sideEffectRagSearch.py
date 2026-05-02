import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

SideEffect_Model = SentenceTransformer('all-MiniLM-L6-v2',device='cuda')
SideEffect_Index = faiss.read_index('specialist/RAGS/sideeffectanalyserRag/sideeffectanalysisdataset/sideEffectContext.bin') 
SideEffect_Chunks = pd.read_parquet('specialist/RAGS/sideeffectanalyserRag/sideeffectanalysisdataset/side_effect_chunks.parquet')

def SideEffectQuerySearch(query,k=10):
    query_vec = SideEffect_Model.encode([query]).astype('float32')

    distance, indices = SideEffect_Index.search(query_vec,k)
    context_list = []

    for i in range(len(indices[0])):
        idx = indices[0][i]

        if idx == -1 or idx >=len(SideEffect_Chunks):
            continue
        row = SideEffect_Chunks.iloc[idx]

        block = f"[Medical Source]: {idx+1} \n{row['Clinical_Context']}"
        context_list.append(block)
    return '\n\n'.join(context_list)