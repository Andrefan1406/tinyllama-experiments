import json

good = 0
bad = 0

with open("train.jsonl", "r", encoding="utf-8", errors="ignore") as f:
    for i, line in enumerate(f, start=1):

        line = line.strip()

        if not line:
            continue

        try:
            obj = json.loads(line)

            if (
                "messages" in obj
                and len(obj["messages"]) >= 2
            ):
                good += 1
            else:
                bad += 1

        except Exception:
            bad += 1

print(f"Корректных примеров: {good}")
print(f"Ошибочных строк: {bad}")