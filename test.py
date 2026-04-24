from specialist.diagnostician import diagnose

while(True):
    prompt = input("hey how are you feeling: ")
    print(diagnose(prompt))

