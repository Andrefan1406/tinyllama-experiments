# Скрипт обучения TinyLlama
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from trl import SFTTrainer

model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

dataset = load_dataset("json", data_files="train.jsonl", split="train")

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=torch.float16
).cuda()

model.train()

def formatting_func(example):
    return tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False
    )

training_args = TrainingArguments(
    output_dir="./tinyllama_ft_6426",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=5e-6,
    num_train_epochs=1,
    logging_steps=25,
    save_steps=500,
    save_total_limit=2,
    fp16=False,
    optim="adafactor",
    report_to="none"
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    processing_class=tokenizer,
    formatting_func=formatting_func
)

trainer.train()

trainer.save_model("./tinyllama_ft_final_6426")
tokenizer.save_pretrained("./tinyllama_ft_final_6426")

print("Обучение завершено")