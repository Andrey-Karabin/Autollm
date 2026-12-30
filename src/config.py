"""Настройки LLM для локального запуска и OpenRouter."""

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

# Провайдер: ollama / openrouter
LLM_PROVIDER = "ollama"

# Режим генерации: prompt / json_mode / json_schema
GENERATION_MODE = "json_schema"
TEMPERATURE = 0
MAX_TOKENS = 1000

# Ollama
OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
OLLAMA_MODEL = "qwen2.5:3b"

# OpenRouter
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL = "nvidia/nemotron-3.5-super-vl:free"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GENERATION_MODES = ("prompt", "json_mode", "json_schema")


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    model: str
    base_url: str
    api_key: str = field(repr=False)
    generation_mode: str
    temperature: float
    max_tokens: int


def load_config() -> LLMConfig:
    if GENERATION_MODE not in GENERATION_MODES:
        raise ValueError(f"Допустимые значения GENERATION_MODE: {', '.join(GENERATION_MODES)}")
    if type(TEMPERATURE) not in (int, float) or not math.isfinite(TEMPERATURE) or TEMPERATURE < 0:
        raise ValueError("TEMPERATURE должна быть неотрицательным числом, например 0 или 0.3.")
    if type(MAX_TOKENS) is not int or MAX_TOKENS < 1:
        raise ValueError("MAX_TOKENS должен быть целым числом больше нуля.")

    if LLM_PROVIDER == "ollama":
        model = OLLAMA_MODEL
        base_url = OLLAMA_BASE_URL
        api_key = "ollama"
    elif LLM_PROVIDER == "openrouter":
        model = OPENROUTER_MODEL
        base_url = OPENROUTER_BASE_URL
        api_key = os.getenv("OPENROUTER_API_KEY") or dotenv_values(PROJECT_ROOT / ".env").get("OPENROUTER_API_KEY")
        if not api_key or not api_key.strip():
            raise ValueError("Укажите OPENROUTER_API_KEY в .env или окружении.")
    else:
        raise ValueError("Допустимые значения LLM_PROVIDER — ollama и openrouter.")

    if not model.strip() or not base_url.strip():
        raise ValueError(f"Укажите модель и адрес API для {LLM_PROVIDER} в src/config.py.")
    return LLMConfig(
        provider=LLM_PROVIDER,
        model=model.strip(),
        base_url=base_url.strip(),
        api_key=api_key.strip(),
        generation_mode=GENERATION_MODE,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
    )
