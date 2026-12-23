"""
Bolivian Contracts RAG — OpenAI-compatible LLM client (Groq, Ollama, OpenAI, OpenRouter, vLLM).

One lightweight adapter built on `httpx` covers both cloud free-tier inference
(Groq) and local inference (Ollama) without locking the project to any vendor SDK.
Implements the `LLMClient` protocol (`__call__(prompt) -> str`) plus a `complete()`
method supporting system messages and JSON mode for structured claim generation.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

import httpx

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_DEFAULT_MODEL = "openai/gpt-oss-120b"
OLLAMA_BASE_URL = "http://localhost:11434/v1"
OPENAI_BASE_URL = "https://api.openai.com/v1"


class LLMError(RuntimeError):
    """Raised when an LLM request fails after retries or returns an invalid payload."""


def _compute_retry_delay(response: httpx.Response, attempt: int) -> float:
    """Respect Retry-After header or provider message (e.g. Groq 'try again in 1.2s'), capped at 25s."""
    retry_after = response.headers.get("retry-after")
    if retry_after:
        try:
            return min(max(float(retry_after), 0.5), 25.0)
        except ValueError:
            pass
    body = response.text or ""
    ms_match = re.search(r"try again in\s+([0-9.]+)\s*ms", body, re.IGNORECASE)
    if ms_match:
        return min(max(float(ms_match.group(1)) / 1000.0 + 0.5, 0.5), 25.0)
    sec_match = re.search(r"try again in\s+([0-9.]+)\s*s", body, re.IGNORECASE)
    if sec_match:
        return min(max(float(sec_match.group(1)) + 0.5, 0.5), 25.0)
    return min(2.0 ** (attempt + 1), 16.0)


def _load_dotenv_if_available() -> None:
    """Load key=value pairs from `.env` (cwd or repo root) without overriding existing env vars."""
    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parent.parent.parent / ".env",
    ]
    for env_path in candidates:
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and val and key not in os.environ:
                os.environ[key] = val
        break


class OpenAICompatibleClient:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        provider_name: str = "openai-compatible",
        temperature: float = 0.0,
        max_tokens: int = 1200,
        timeout: float = 45.0,
        max_retries: int = 4,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.provider_name = provider_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self._transport = transport

    @classmethod
    def for_groq(
        cls,
        api_key: str | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> OpenAICompatibleClient:
        resolved_key = api_key or os.getenv("GROQ_API_KEY")
        if not resolved_key:
            raise ValueError(
                "Groq API key required. Set GROQ_API_KEY or pass api_key=... "
                "(free key available at https://console.groq.com/keys)."
            )
        return cls(
            base_url=GROQ_BASE_URL,
            model=model or os.getenv("GROQ_MODEL", GROQ_DEFAULT_MODEL),
            api_key=resolved_key,
            provider_name="groq",
            **kwargs,
        )

    @classmethod
    def for_ollama(
        cls,
        model: str | None = None,
        base_url: str | None = None,
        **kwargs: Any,
    ) -> OpenAICompatibleClient:
        return cls(
            base_url=base_url or os.getenv("OLLAMA_BASE_URL", OLLAMA_BASE_URL),
            model=model or os.getenv("OLLAMA_MODEL", "llama3.1:8b"),
            api_key="ollama",
            provider_name="ollama",
            timeout=kwargs.pop("timeout", 120.0),
            **kwargs,
        )

    @classmethod
    def from_env(cls) -> OpenAICompatibleClient | None:
        """
        Auto-configure from environment variables (also loads `.env` if present).
        Priority:
          1. LLM_BASE_URL + LLM_MODEL (custom OpenAI-compatible provider)
          2. GROQ_API_KEY (recommended free tier)
          3. OPENAI_API_KEY
          4. OLLAMA_MODEL (local Ollama)
        Returns None if no provider is configured (system runs in retrieval+NLI mode).
        """
        _load_dotenv_if_available()
        if os.getenv("LLM_BASE_URL") and os.getenv("LLM_MODEL"):
            return cls(
                base_url=os.environ["LLM_BASE_URL"],
                model=os.environ["LLM_MODEL"],
                api_key=os.getenv("LLM_API_KEY"),
                provider_name="custom",
            )
        if os.getenv("GROQ_API_KEY"):
            return cls.for_groq()
        if os.getenv("OPENAI_API_KEY"):
            return cls(
                base_url=OPENAI_BASE_URL,
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                api_key=os.environ["OPENAI_API_KEY"],
                provider_name="openai",
            )
        if os.getenv("OLLAMA_MODEL"):
            return cls.for_ollama()
        return None

    def __call__(self, prompt: str) -> str:
        """`LLMClient` protocol entry point."""
        return self.complete(prompt)

    def list_models(self) -> list[str]:
        """Query `/models` on the configured provider and return sorted model IDs."""
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        url = f"{self.base_url}/models"
        with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
            response = client.get(url, headers=headers)
            response.raise_for_status()
            data = response.json().get("data") or []
            return sorted(str(m["id"]) for m in data if isinstance(m, dict) and "id" in m)

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.base_url}/chat/completions"
        last_exc: Exception | None = None

        with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
            for attempt in range(self.max_retries + 1):
                try:
                    response = client.post(url, json=payload, headers=headers)
                    if response.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                        delay = _compute_retry_delay(response, attempt)
                        time.sleep(delay)
                        continue
                    response.raise_for_status()
                    data = response.json()
                    content = data["choices"][0]["message"]["content"]
                    if not isinstance(content, str):
                        raise LLMError(f"Unexpected LLM content type: {type(content)!r}")
                    return content
                except httpx.HTTPStatusError as exc:
                    detail = exc.response.text[:300].strip()
                    last_exc = LLMError(f"HTTP {exc.response.status_code}: {detail}")
                    break
                except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                    last_exc = exc
                    if attempt < self.max_retries and isinstance(exc, httpx.TransportError):
                        time.sleep(min(2.0**attempt, 4.0))
                        continue
                    break

        raise LLMError(
            f"LLM call failed ({self.provider_name}/{self.model} at {url}): {last_exc}"
        ) from last_exc
