"""Провайдеры LLM: локальные (Ollama, LM Studio и др. OpenAI-совместимые) и облачные.

Все провайдеры опциональны. Ошибки сети/конфигурации поднимаются как ``LLMError``,
чтобы разбор партии мог откатиться к детерминированному отчёту.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from typing import Protocol

from ..config import LLMSettings

log = logging.getLogger(__name__)

DEFAULT_MODELS = {
    "ollama": "llama3.1",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-opus-5-5",
}
DEFAULT_URLS = {
    "ollama": "http://localhost:11434",
    "openai": "https://api.openai.com/v1",
}


class LLMError(RuntimeError):
    pass


class LLMProvider(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


def _post_json(url: str, payload: dict, headers: dict[str, str], timeout: float) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:500]
        raise LLMError(f"HTTP {exc.code}: {body}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LLMError(f"Сервер LLM недоступен: {exc}") from exc
    except ValueError as exc:
        raise LLMError(f"Некорректный ответ LLM: {exc}") from exc


class OllamaProvider:
    """Локальная модель через Ollama (https://ollama.com)."""

    name = "ollama"

    def __init__(self, s: LLMSettings) -> None:
        self.base = (s.base_url or DEFAULT_URLS["ollama"]).rstrip("/")
        self.model = s.model or DEFAULT_MODELS["ollama"]
        self.timeout = s.timeout

    def complete(self, system: str, user: str) -> str:
        res = _post_json(
            f"{self.base}/api/chat",
            {
                "model": self.model,
                "stream": False,
                "options": {"temperature": 0.2},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            },
            {},
            self.timeout,
        )
        try:
            return str(res["message"]["content"])
        except (KeyError, TypeError) as exc:
            raise LLMError("Неожиданный формат ответа Ollama") from exc


class OpenAICompatibleProvider:
    """Любой сервер с API /chat/completions: LM Studio, llama.cpp server, vLLM, облачные сервисы."""

    name = "openai"

    def __init__(self, s: LLMSettings) -> None:
        self.base = (s.base_url or DEFAULT_URLS["openai"]).rstrip("/")
        self.model = s.model or DEFAULT_MODELS["openai"]
        self.api_key = s.api_key
        if not self.api_key and self.base == DEFAULT_URLS["openai"]:  # чужому серверу ключ OpenAI не отправляем
            self.api_key = os.environ.get("OPENAI_API_KEY", "")
        self.timeout = s.timeout

    def complete(self, system: str, user: str) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        res = _post_json(
            f"{self.base}/chat/completions",
            {
                "model": self.model,
                "temperature": 0.2,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            },
            headers,
            self.timeout,
        )
        try:
            return str(res["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("Неожиданный формат ответа /chat/completions") from exc


class AnthropicProvider:
    """Claude через официальный SDK ``anthropic`` (pip install anthropic).

    Ключ: поле в настройках, переменная ANTHROPIC_API_KEY или профиль ``ant auth login``.
    """

    name = "anthropic"

    def __init__(self, s: LLMSettings) -> None:
        try:
            import anthropic
        except ImportError as exc:
            raise LLMError("Установите пакет: pip install anthropic") from exc
        self._anthropic = anthropic
        kwargs: dict = {"timeout": s.timeout}
        if s.api_key:
            kwargs["api_key"] = s.api_key
        if s.base_url:
            kwargs["base_url"] = s.base_url
        self.client = anthropic.Anthropic(**kwargs)
        self.model = s.model or DEFAULT_MODELS["anthropic"]

    def complete(self, system: str, user: str) -> str:
        a = self._anthropic
        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": "medium"},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except a.AuthenticationError as exc:
            raise LLMError("Неверный ключ Anthropic API (или выполните `ant auth login`)") from exc
        except a.RateLimitError as exc:
            raise LLMError("Превышен лимит запросов Anthropic API, попробуйте позже") from exc
        except a.APIStatusError as exc:
            raise LLMError(f"Ошибка Anthropic API ({exc.status_code}): {exc.message}") from exc
        except a.APIConnectionError as exc:
            raise LLMError("Нет соединения с Anthropic API") from exc
        if response.stop_reason == "refusal":
            raise LLMError("Модель отклонила запрос")
        text = "".join(b.text for b in response.content if b.type == "text")
        if not text.strip():
            raise LLMError("Пустой ответ модели")
        return text


def make_provider(s: LLMSettings) -> LLMProvider | None:
    kind = (s.provider or "none").lower()
    if kind == "none":
        return None
    if kind == "ollama":
        return OllamaProvider(s)
    if kind in ("openai", "lmstudio", "openai-compatible"):
        return OpenAICompatibleProvider(s)
    if kind == "anthropic":
        return AnthropicProvider(s)
    raise LLMError(f"Неизвестный провайдер LLM: {s.provider}")
