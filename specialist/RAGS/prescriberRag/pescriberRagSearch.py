import pandas as pd
import faiss

#Prescriber_Model = SentenceTransformer('all-MiniLM-L6-v2',device='cuda')
Prescriber_Index = faiss.read_index('specialist/RAGS/prescriberRag/prescriptiondataset/prescriberContext.bin')
Prescriber_Chunk = pd.read_parquet('specialist/RAGS/prescriberRag/prescriptiondataset/prescriber_chunks.parquet')

def prescriberQueryContextRag(query, ST_Model ,k=10):
    query_vec = ST_Model.encode([query]).astype('float32')

    distance, indices = Prescriber_Index.search(query_vec,k)
    context_list=[]
    for i in range(len(indices[0])):
        idx = indices[0][i]
        if idx == -1: continue
        row = Prescriber_Chunk.iloc[idx]
        block = f"[Source: {idx+1}]\n{row['QNA']}"
        context_list.append(block)
    
    return '\n\n'.join(context_list)
