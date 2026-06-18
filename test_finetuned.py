# Проверка дообученной модели
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_path = "./tinyllama_ft_final"

tokenizer = AutoTokenizer.from_pretrained(model_path)

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    dtype=torch.float16,
    device_map="cuda"
)

prompt = "Что такое ИВПП?"

inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

outputs = model.generate(
    **inputs,
    max_new_tokens=100,
    do_sample=False
)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))