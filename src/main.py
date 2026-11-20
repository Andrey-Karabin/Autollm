import os
from dotenv import load_dotenv
from openai import AsyncOpenAI, RateLimitError
import asyncio

load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MODEL = os.getenv("OPENROUTER_MODEL", "google/gemma-4-26b-a4b-it:free")
USE_JSON_MODE = True             # Если модель не поддерживает JSON mode — поставьте False
MAX_OUTPUT_TOKENS = 700
MAX_CONCURRENT_REQUESTS = 3       # Не отправляем слишком много запросов одновременно
BATCH_N = 4                      # Размер учебного бенчмарка (1–16)

API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
if not API_KEY:
    raise ValueError("Нужен OPENROUTER_API_KEY. Получите ключ в openrouter.ai/settings/keys")

client = AsyncOpenAI(
    api_key=API_KEY,
    base_url=OPENROUTER_BASE_URL,
    timeout=60.0,
    max_retries=0,  # Отключаем скрытые повторы: их обсудим как отдельный механизм надёжности
)
request_gate = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)

print("OpenRouter настроен. Модель:", MODEL)
print("JSON mode:", USE_JSON_MODE, "| Одновременных запросов не более:", MAX_CONCURRENT_REQUESTS)





async def main():
    try:
        probe = await client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": "1+1="}],
                max_tokens=30,
                temperature=0,
            )
        print("Ответ модели:", probe.choices[0].message.content)
    except RateLimitError as e:
        print("Ошибка ограничения API:", e)
        print("Ответ сервера:", e.response.text)

if __name__ == "__main__":
    asyncio.run(main())