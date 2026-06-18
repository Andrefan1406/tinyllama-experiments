# Определить максимальную длину контекста для обучения
from transformers import AutoModelForCausalLM
import torch

model = AutoModelForCausalLM.from_pretrained(
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    torch_dtype=torch.float16
).cuda()

model.train()

for seq_len in [64, 128, 256, 512, 1024]:
    try:
        print(f"\nПроверка {seq_len}")

        x = torch.randint(
            0,
            32000,
            (1, seq_len),
            device="cuda"
        )

        out = model(x, labels=x)
        loss = out.loss
        loss.backward()

        print("OK")

        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

    except Exception as e:
        print("Ошибка:", e)
        break