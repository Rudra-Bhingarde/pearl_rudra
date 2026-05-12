
from specialist.diagnostician import diagnose
from specialist.prescriber import prescribe
from specialist.sideEffectAnalyser import analyze_side_effects
from sentence_transformers import SentenceTransformer
from langchain_ollama import OllamaLLM
LLM = OllamaLLM(model="gemma3:4b")
ST_Model = SentenceTransformer('all-MiniLM-L6-v2')

while(True):
    prompt = input("hey how are you feeling: ")
    diagnosis = diagnose(prompt,ST_Model=ST_Model,LLM=LLM)
    print(f'[diagnosis]:\n{diagnosis}')
    prescription = prescribe(f'[Original Query]:{prompt} \n\n[Potential Diagnosis]: \n\n{diagnosis}',ST_Model=ST_Model,LLM=LLM)
    print(f'[prescription]:\n{prescription}')
    sideeffect = analyze_side_effects(f'[original symptoms]:{prompt} \n\n[diagnosis]: \n\n{diagnosis} \n\n [prescription]: \n\n{prescription}',ST_Model=ST_Model,LLM=LLM)
    print(f'[side effects]:{sideeffect}')

