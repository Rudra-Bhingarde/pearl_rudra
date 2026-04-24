from langchain_ollama import OllamaLLM
def diagnose(symptoms):
    diagnostician = OllamaLLM(model="gemma3:1b")
    prompt = f'''You are a diagnostic assistant. Your goal is to analyze symptoms and provide a 
        list of potential diagnoses based on medical probability. 

        Strict Rules:
        1. Provide ONLY the names of the potential conditions.
        2. Do not include introductory filler (e.g., "Based on your symptoms...").
        3. Do not include medical advice or disclaimers in the output (I am aware of the risks).
        4. Rank them from "Most Likely" to "Differential" (less likely).
        5. Use concise, professional medical terminology.
        6. add cronological numbering.
        {symptoms}'''
    response = diagnostician.invoke(prompt)
    return response