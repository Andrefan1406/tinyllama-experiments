from transformers import AutoModelForCausalLM
import torch

model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

print("Память до загрузки:")

free, total = torch.cuda.mem_get_info()
print(round(free/1024**3, 2), "GB свободно")

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="cuda"
)

print("Память после загрузки:")

free, total = torch.cuda.mem_get_info()
print(round(free/1024**3, 2), "GB свободно")

input("Нажмите Enter для завершения...")