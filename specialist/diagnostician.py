from langchain_ollama import OllamaLLM

from specialist.RAGS.diagnosticianRag.diagnosticianRagSearch import diagnosisQueryContextRag
def diagnose(symptoms):
    diagnostician = OllamaLLM(model="gemma3:4b")
    prompt = f'''You are a diagnostic assistant. Your goal is to analyze symptoms and provide a 
        list of potential diagnoses based on medical probability. 

        Strict Rules:
        1. Provide ONLY the names of the potential conditions.
        2. Do not include introductory filler (e.g., "Based on your symptoms...").
        3. Do not include medical advice or disclaimers in the output (I am aware of the risks).
        4. Rank them from "Most Likely" to "Differential" (less likely).
        5. Use concise, professional medical terminology,  as well as give their generic names which are used in day to day life as well.
        6. add cronological numbering.
        Current Patient Sysmptoms: {symptoms}
        Context from RAG (not the same patient so don't completely rely on the following data thing for yourself logically): {diagnosisQueryContextRag(symptoms,10)}
        '''
    response = diagnostician.invoke(prompt)
    return response

# Context from RAG (not the same patient so don't completely rely on the data following data thing for your self logically): {diagnosisQueryContextRag(symptoms,10)}