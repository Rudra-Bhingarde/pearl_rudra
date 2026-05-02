from langchain_ollama import OllamaLLM
# Import the retriever we created in the previous step
from specialist.RAGS.sideeffectanalyserRag.sideEffectRagSearch import SideEffectQuerySearch

def analyze_side_effects(patient_data):
    """
    Analyzes a patient's symptoms against their current prescriptions and allergies
    to identify potential adverse drug reactions (ADRs).
    
    patient_data expected format: 
    "Symptoms: [symptoms], Prescriptions: [drugs], Allergies: [allergies]"
    """
    # Using Gemma 3 for the analysis
    analyzer = OllamaLLM(model="gemma3:4b")
    
    # Retrieve clinical side-effect context based on the patient's current drugs and symptoms
    # k=5 is usually sufficient for focused side-effect analysis
    context = SideEffectQuerySearch(patient_data, k=10)
    
    prompt = f'''
    ### ROLE
    You are a Senior Clinical Safety Specialist and Pharmacologist. Your objective is to perform a rigorous Adverse Drug Reaction (ADR) analysis by cross-referencing a patient's profile against clinical knowledge.

    ### INPUT DATA
    1. PATIENT PROFILE:
    {patient_data}

    2. REFERENCE CLINICAL CONTEXT (Use for pharmacological reference only):
    {context}

    ### TASK REQUIREMENTS
    Analyze the patient's reported symptoms and existing allergies against their current prescriptions using the provided clinical context.

    ### ANALYTICAL STEPS (Internal Logic)
    - Cross-reference reported symptoms with the "Side Effects" listed in the reference context for each prescribed medication.
    - Compare the "Chemical Class" of each prescription against the patient's "Known Allergies" to identify potential cross-reactivity or contraindications.
    - Distinguish between common side effects and clinical manifestations of an allergic reaction.

    ### OUTPUT FORMATTING RULES
    1. Categorize findings into three distinct sections: "Likely Side Effects", "Allergy Alerts", and "Unrelated Symptoms".
    2. For every medication, provide a bulleted report detailing:
    - The specific side effect matches relative to the patient's symptoms.
    - Any identified allergic risks based on Chemical Class.
    3. Use precise clinical terminology (e.g., "Hypersensitivity Type," "Pharmacological Synergy," "Idiosyncratic Reaction").
    4. Provide a clear conclusion on which specific medication is the most probable causative agent for the patient's distress.
    5. STRIKE ZONE: No introductory filler, no closing disclaimers, and no mention of "RAG" or "retrieved data."
    6. Ensure the response is a clean, structured safety report optimized for a clinical dashboard.

    ### ANALYSIS REPORT
    '''
    
    response = analyzer.invoke(prompt)
    return response