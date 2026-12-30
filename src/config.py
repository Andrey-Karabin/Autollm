"""Настройки LLM для локального запуска и OpenRouter."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    model: str
    base_url: str
    api_key: str = field(repr=False)


def load_config() -> LLMConfig:
    # Не записываем .env в os.environ, чтобы изменения были видны при повторном запуске ячейки.
    settings = {**dotenv_values(PROJECT_ROOT / ".env"), **os.environ}

    def read(name: str, default: str = "") -> str:
        return (settings.get(name) or "").strip() or default

    provider = read("LLM_PROVIDER", "ollama").lower()
    if provider == "ollama":
        return LLMConfig(
            provider=provider,
            model=read("OLLAMA_MODEL", "qwen2.5:3b"),
            base_url=read("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1"),
            api_key="ollama",
        )
    if provider == "openrouter":
        api_key = read("OPENROUTER_API_KEY")
        model = read("OPENROUTER_MODEL")
        if not api_key or not model:
            raise ValueError("Укажите OPENROUTER_API_KEY и OPENROUTER_MODEL в .env или окружении.")
        return LLMConfig(
            provider=provider,
            model=model,
            base_url=read("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            api_key=api_key,
        )
    raise ValueError("Допустимые значения LLM_PROVIDER — ollama и openrouter.")
