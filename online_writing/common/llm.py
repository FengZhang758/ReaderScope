from __future__ import annotations

import os

from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from online_writing.config.config import Config

_CHAT_MODEL_CACHE: dict[tuple[str, float, str, int, int], object] = {}


def get_chat_model(
    model_name,
    temperature,
    base_url="",  ####mainly for ollama model
):
    timeout = int(getattr(Config, "timeout", 60))
    max_tokens = int(getattr(Config, "max_tokens", 8000))
    effective_base_url = str(base_url)
    if model_name in {"gpt-4o-mini", "deepseek-v4-flash"}:
        effective_base_url = os.getenv("OPENAI_BASE_URL")
    cache_key = (str(model_name), float(temperature), effective_base_url, timeout, max_tokens)
    cached_model = _CHAT_MODEL_CACHE.get(cache_key)
    if cached_model is not None:
        return cached_model

    # Ollama
    if model_name in {"llama3.1:8b-instruct-fp16", "qwen3:8b", "mistral:7b"}:
        chat_model = ChatOllama(
            model=model_name, temperature=temperature, base_url=effective_base_url
        )

    # OpenAI
    elif model_name in {
        "gpt-4o-mini",
        "gemini-2.5-flash-lite-preview-09-2025",
        "gemini-2.5-flash-lite",
        "deepseek-v4-flash",
        "llama-3.2-1b-instruct",
    }:
        openai_api_key = os.getenv("OPENAI_API_KEY")
        chat_model = ChatOpenAI(
            model=model_name,
            temperature=temperature,
            max_retries=Config.max_retries,
            timeout=Config.timeout,
            base_url=effective_base_url,
            api_key=openai_api_key,
            max_tokens=Config.max_tokens,
        )

    else:
        raise ValueError(f"Model '{model_name}' is not supported.")

    _CHAT_MODEL_CACHE[cache_key] = chat_model
    return chat_model
