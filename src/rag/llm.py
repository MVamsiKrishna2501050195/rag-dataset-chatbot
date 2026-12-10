"""Step 6 - LLM clients (Groq cloud API or a local Ollama server)."""

from __future__ import annotations

import os
import re
from typing import Protocol

import requests

from .config import (
    GROQ_DEFAULT_MODEL,
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
    LLM_TIMEOUT_SECONDS,
    OLLAMA_BASE_URL,
    OLLAMA_DEFAULT_MODEL,
)


class LLMError(RuntimeError):
    """Raised when the language model cannot produce an answer."""


class LLMClient(Protocol):
    name: str

    def generate(self, system_prompt: str, user_prompt: str) -> str: ...


class GroqClient:
    """Groq chat-completions API. Reads the key from GROQ_API_KEY."""

    def __init__(self, model: str = GROQ_DEFAULT_MODEL, api_key: str | None = None) -> None:
        key = api_key or os.environ.get("GROQ_API_KEY")
        if not key:
            raise LLMError("GROQ_API_KEY is not set. Add it to your .env file or environment.")
        from groq import Groq

        self.model = model
        self.name = f"Groq · {model}"
        self._client = Groq(api_key=key, timeout=LLM_TIMEOUT_SECONDS)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=LLM_TEMPERATURE,
                max_tokens=LLM_MAX_TOKENS,
            )
        except Exception as exc:  # groq raises several error types
            raise LLMError(f"Groq request failed: {exc}") from exc
        return strip_reasoning(response.choices[0].message.content or "")


class OllamaClient:
    """Local Ollama server (https://ollama.com), no API key needed."""

    def __init__(self, model: str = OLLAMA_DEFAULT_MODEL, base_url: str | None = None) -> None:
        self.model = model
        self.name = f"Ollama · {model}"
        self._url = (base_url or os.environ.get("OLLAMA_BASE_URL", OLLAMA_BASE_URL)).rstrip("/")

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {"temperature": LLM_TEMPERATURE, "num_predict": LLM_MAX_TOKENS},
        }
        try:
            response = requests.post(f"{self._url}/api/chat", json=payload, timeout=LLM_TIMEOUT_SECONDS * 3)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise LLMError(
                f"Ollama request failed ({exc}). Is Ollama running and is '{self.model}' pulled?"
            ) from exc
        return strip_reasoning(response.json().get("message", {}).get("content", ""))


def strip_reasoning(text: str) -> str:
    """Remove <think>...</think> blocks some reasoning models put in the reply, and
    turn full-width citation brackets 【12】 (used by GPT-OSS) into the requested [12]."""
    answer = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return re.sub(r"【\s*([^】]+?)\s*】", r"[\1]", answer).strip()


def make_client(provider: str, model: str | None = None) -> LLMClient:
    provider_key = provider.lower()
    if provider_key == "groq":
        return GroqClient(model or GROQ_DEFAULT_MODEL)
    if provider_key == "ollama":
        return OllamaClient(model or OLLAMA_DEFAULT_MODEL)
    raise LLMError(f"Unknown provider '{provider}'. Choose Groq or Ollama.")
