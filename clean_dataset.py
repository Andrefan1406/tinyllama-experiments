import json

good = []

with open("train.jsonl", "r", encoding="utf-8", errors="ignore") as f:
    for line in f:

        line = line.strip()

        if not line:
            continue

        try:
            obj = json.loads(line)

            if "messages" in obj:
                good.append(obj)

        except:
            pass

with open("train_clean.jsonl", "w", encoding="utf-8") as f:
    for row in good:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print("Сохранено:", len(good))