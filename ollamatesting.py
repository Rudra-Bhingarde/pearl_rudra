from langchain_ollama import OllamaLLM

# The parameter is num_gpu, but it must be passed correctly
# 30 layers is usually enough to cover the whole 4b model
model = OllamaLLM(
    model='gemma3:4b'      # Increased to ensure all layers are covered# Keep this low as discussed to fit VRAM
)

print(model.invoke("hello"))