import torch

print("GPU:", torch.cuda.get_device_name(0))

free, total = torch.cuda.mem_get_info()

print("Свободно:", round(free / 1024**3, 2), "GB")
print("Всего:", round(total / 1024**3, 2), "GB")