import json

total = 0
count = 0

with open("train_clean.jsonl", encoding="utf-8") as f:
    for line in f:
        obj = json.loads(line)

        txt = ""

        for m in obj["messages"]:
            txt += m["content"]

        total += len(txt)
        count += 1

print("Примеров:", count)
print("Средняя длина:", total // count)