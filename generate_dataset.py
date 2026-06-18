# Генератор датасетов через локальную Ollama
import json
import requests
from pathlib import Path
import time
import re

# =========================
# НАСТРОЙКИ
# =========================

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen3:latest"

SOURCE_FILE = Path("source.txt")
OUTPUT_FILE = Path("train_generated.jsonl")

CHUNK_SIZE = 1000
EXAMPLES_PER_CHUNK = 3

REQUEST_TIMEOUT = 600
SLEEP_BETWEEN_CHUNKS = 1
MAX_RETRIES = 3


def split_text(text: str, chunk_size: int = 1000):
    chunks = []
    text = text.replace("\r", "\n")
    parts = text.split("\n\n")

    current = ""

    for part in parts:
        if len(current) + len(part) < chunk_size:
            current += part + "\n\n"
        else:
            if current.strip():
                chunks.append(current.strip())
            current = part + "\n\n"

    if current.strip():
        chunks.append(current.strip())

    return chunks


def remove_thinking(text: str):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<thinking>.*?</thinking>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return text.strip()


def ask_llm(chunk: str, examples_count: int):
    prompt = f"""
НЕ РАССУЖДАЙ.
НЕ ВЫВОДИ <think>.
НЕ ВЫВОДИ <thinking>.
НЕ ДОБАВЛЯЙ ПОЯСНЕНИЯ.
ВЕРНИ ТОЛЬКО JSONL.

Ты создаешь датасет для fine-tuning языковой модели.

На основе текста ниже создай {examples_count} обучающих примеров в формате JSONL.

Требования:
1. Каждый пример должен быть отдельной строкой JSON.
2. Формат строго такой:
{{"messages":[{{"role":"user","content":"Вопрос"}},{{"role":"assistant","content":"Ответ"}}]}}
3. Вопросы должны быть на русском языке.
4. Ответы должны быть краткими, точными и деловыми.
5. Не добавляй текст вне JSONL.
6. Не выдумывай факты, используй только данный текст.
7. Делай разные типы вопросов:
   - определения;
   - кто отвечает;
   - порядок действий;
   - сроки;
   - запреты;
   - что делать в ситуации.

ТЕКСТ:
{chunk}
"""

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.post(
                OLLAMA_URL,
                json={
                    "model": MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "think": False,
                    "options": {
                        "temperature": 0.2,
                        "num_ctx": 4096
                    }
                },
                timeout=REQUEST_TIMEOUT
            )

            response.raise_for_status()

            data = response.json()
            raw = data.get("response", "")

            return remove_thinking(raw)

        except requests.exceptions.RequestException as e:
            wait = 10 * attempt
            print(f"Ошибка запроса: {e}")
            print(f"Повтор через {wait} сек...")
            time.sleep(wait)

    print("LLM не ответила после нескольких попыток.")
    return ""


def clean_jsonl(raw_text: str):
    lines = []

    raw_text = remove_thinking(raw_text)

    for line in raw_text.splitlines():
        line = line.strip()

        if not line:
            continue

        if line.startswith("```"):
            continue

        if not line.startswith("{"):
            continue

        try:
            obj = json.loads(line)

            if "messages" not in obj:
                continue

            messages = obj["messages"]

            if not isinstance(messages, list):
                continue

            if len(messages) != 2:
                continue

            if messages[0].get("role") != "user":
                continue

            if messages[1].get("role") != "assistant":
                continue

            lines.append(json.dumps(obj, ensure_ascii=False))

        except Exception:
            continue

    return lines


def load_existing_examples():
    if not OUTPUT_FILE.exists():
        return []

    examples = []

    with OUTPUT_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(line)

    return examples


def append_examples(examples):
    with OUTPUT_FILE.open("a", encoding="utf-8") as f:
        for example in examples:
            f.write(example + "\n")


def main():
    if not SOURCE_FILE.exists():
        print("Нет файла source.txt")
        print("Создай source.txt и вставь туда текст регламента.")
        return

    text = SOURCE_FILE.read_text(encoding="utf-8")
    chunks = split_text(text, CHUNK_SIZE)

    print(f"Найдено фрагментов: {len(chunks)}")
    print(f"Модель: {MODEL}")

    total_examples = len(load_existing_examples())

    for i, chunk in enumerate(chunks, start=1):
        print(f"\nОбработка фрагмента {i}/{len(chunks)}...")

        raw = ask_llm(chunk, EXAMPLES_PER_CHUNK)

        if not raw.strip():
            print("Пустой ответ. Фрагмент пропущен.")
            continue

        examples = clean_jsonl(raw)

        if not examples:
            print("JSONL не найден. Фрагмент пропущен.")
            print("Сырой ответ модели:")
            print(raw[:1000])
            continue

        append_examples(examples)

        total_examples += len(examples)

        print(f"Получено примеров: {len(examples)}")
        print(f"Всего сохранено: {total_examples}")

        time.sleep(SLEEP_BETWEEN_CHUNKS)

    print("\nГотово.")
    print(f"Создан файл: {OUTPUT_FILE}")
    print(f"Всего примеров: {total_examples}")


if __name__ == "__main__":
    main()