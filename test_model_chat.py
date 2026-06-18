from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_path = "./tinyllama_ft_final"

tokenizer = AutoTokenizer.from_pretrained(model_path)

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    dtype=torch.float16,
    device_map="cuda"
)

questions = [
    "Что такое ЛЗК?",
    "Кто заполняет лимитно-заборную карту?",
    "Что делать при превышении лимита материалов?",
    "Кто отвечает за хранение оригинала ЛЗК?",
    "Как оформляется возврат неиспользованных материалов?"
]

for q in questions:
    messages = [
        {"role": "user", "content": q}
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    outputs = model.generate(
        **inputs,
        max_new_tokens=120,
        do_sample=False,
        temperature=None,
        top_p=None,
        pad_token_id=tokenizer.eos_token_id
    )

    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

    print("\n======================")
    print("ВОПРОС:", q)
    print("ОТВЕТ:")
    print(answer)