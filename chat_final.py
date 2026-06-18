from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


MODEL_PATH = r"C:\Users\a.kuznecov\ai\TinyLlama-Finetune\tinyllama_ft_final_6426"

print("Путь к модели:", MODEL_PATH)

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True
)

model = AutoModelForCausalLM.from_pretrained(
    str(MODEL_PATH),
    torch_dtype=torch.float16,
    device_map="auto",
    local_files_only=True
)
print("Модель загружена. Для выхода введи exit")

while True:
    question = input("\nВы: ")

    if question.lower() in ["exit", "quit"]:
        break

    prompt = f"Вопрос: {question}\nОтвет:"

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            repetition_penalty=1.1
        )

    answer = tokenizer.decode(output[0], skip_special_tokens=True)

    print("\nМодель:")
    print(answer)