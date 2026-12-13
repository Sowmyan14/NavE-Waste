"""Chat calls to OpenRouter: an opt-in alternative to the local Ollama client.

Using this sends data off the machine: the object's crop (a metadata-free JPEG), the system prompt and
the user prompt (category, brand, the user's answers and the reviewed passages). The Ollama client
keeps its loopback-only rule; this client exists so that choice is explicit, never a fallback.

Same ``chat(system, user, images, schema)`` interface and the same errors (``ModelUnavailable``,
``ModelTimeout``) as ``OllamaClient``, so generate.py and mapping.py need no changes.
"""
from __future__ import annotations

import base64
import os

from . import config
from .ollama_client import ModelUnavailable, _post


class MissingKeyError(ValueError):
    pass


class OpenRouterClient:
    def __init__(self, url: str = config.OPENROUTER_URL, model: str = config.OPENROUTER_MODEL,
                 key_env: str = config.OPENROUTER_KEY_ENV, timeout: float = config.MODEL_TIMEOUT_S):
        key = os.environ.get(key_env, "").strip()
        if not key:
            raise MissingKeyError(f"environment variable {key_env} is not set or empty")
        self.url, self.model, self.timeout = url.rstrip("/"), model, timeout
        self._headers = {"Authorization": f"Bearer {key}"}

    def chat(self, system: str, user: str, images: list[bytes], schema: dict) -> str:
        content: list[dict] = [{"type": "text", "text": user}]
        for img in images:  # the RAG only sends JPEGs (images.py)
            data = base64.b64encode(img).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}})
        reply = _post(f"{self.url}/chat/completions", {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
            "temperature": config.TEMPERATURE,
            # Ollama's `format` equivalent. require_parameters routes only to providers that honour it,
            # so the reply is held to the schema instead of being free text.
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "reply", "strict": True, "schema": schema}},
            "provider": {"require_parameters": True},
        }, self.timeout, headers=self._headers)
        choices = reply.get("choices")
        message = choices[0].get("message") if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
        text = message.get("content") if isinstance(message, dict) else None
        if not isinstance(text, str) or not text.strip():
            raise ModelUnavailable("model sent no content")
        return text
