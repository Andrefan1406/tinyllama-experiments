from transformers import AutoModelForCausalLM
import torch

model = AutoModelForCausalLM.from_pretrained(
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    torch_dtype=torch.float16
).cuda()

model.train()

x = torch.randint(
    0,
    32000,
    (1, 64),
    device="cuda"
)

out = model(x, labels=x)

loss = out.loss

print("Loss:", loss.item())

loss.backward()

print("Backward прошел успешно")