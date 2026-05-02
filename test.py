from specialist.diagnostician import diagnose
from specialist.prescriber import prescribe

while(True):
    prompt = input("hey how are you feeling: ")
    diagnosis = diagnose(prompt)
    print(f'[diagnosis]:\n{diagnosis}')
    prescription = prescribe(diagnosis)
    print(f'[prescription]:\n{prescription}')
    sideeffect = sideeffect_analyse(f'[diagnosis]: \n\n{diagnosis} \n\n [prescription]: \n\n{prescription}')

