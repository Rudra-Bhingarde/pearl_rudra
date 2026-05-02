from specialist.diagnostician import diagnose
from specialist.prescriber import prescribe
from specialist.sideEffectAnalyser import analyze_side_effects

while(True):
    prompt = input("hey how are you feeling: ")
    diagnosis = diagnose(prompt)
    print(f'[diagnosis]:\n{diagnosis}')
    prescription = prescribe(f'[Original Query]:{prompt} \n\n[Potential Diagnosis]: \n\n{diagnosis}')
    print(f'[prescription]:\n{prescription}')
    sideeffect = analyze_side_effects(f'[original symptoms]:{prompt} \n\n[diagnosis]: \n\n{diagnosis} \n\n [prescription]: \n\n{prescription}')
    print(f'[side effects]:{sideeffect}')

