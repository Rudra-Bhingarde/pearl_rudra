from langchain_ollama import OllamaLLM
from specialist.RAGS.prescriberRag.pescriberRagSearch import prescriberQueryContextRag

def prescribe(diagnoses):
    """
    Takes the output from the diagnostician, retrieves treatment context,
    and generates a recovery/prescription plan.
    """
    prescriber = OllamaLLM(model="gemma3:4b")
    
    # We use the diagnoses list as the query for the RAG to find relevant treatments
    context = prescriberQueryContextRag(diagnoses, k=10)
    
    prompt = f'''You are a medical prescriber and recovery specialist. Your goal is to provide 
    a highly professional recovery plan based on the following suspected conditions.

    Potential Diagnoses:
    {diagnoses}

    Strict Rules:
    1. Provide a specific "Action Plan" for each condition listed.
    2. Include recommended lifestyle adjustments and standard clinical recovery steps.
    3. Use professional medical terminology alongside clear, understandable explanations.
    4. Do not include introductory filler or closing disclaimers.
    5. Format as a clean, bulleted recovery roadmap.
    6. Ensure the advice is strictly based on the provided context where applicable.
    7. give over the counter medications and prescriptions as well.

    Context from RAG (not the same patient so don't completely rely on the data following data thing for your self logically):{context}
    '''
    
    response = prescriber.invoke(prompt)
    return response