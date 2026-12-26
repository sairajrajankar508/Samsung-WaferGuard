"""LLM providers behind one interface. ``rule`` needs no network and no key."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import httpx
from pydantic import BaseModel

from waferguard.config import Settings


@dataclass(slots=True, frozen=True)
class Message:
    role: str  # system | user | assistant
    content: str


@dataclass(slots=True, frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(slots=True, frozen=True)
class LLMResult:
    text: str
    parsed: BaseModel | None = None


def extract_json(text: str) -> str:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("model reply contains no JSON object")
    return text[start : end + 1]


class LLMProvider(ABC):
    name: ClassVar[str] = "base"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @abstractmethod
    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResult: ...

    def _result(self, text: str, response_model: type[BaseModel] | None) -> LLMResult:
        if response_model is None:
            return LLMResult(text)
        return LLMResult(text, response_model.model_validate(json.loads(extract_json(text))))


class ProviderFactory:
    _registry: ClassVar[dict[str, type[LLMProvider]]] = {}

    @classmethod
    def register(cls, key: str) -> Callable[[type[LLMProvider]], type[LLMProvider]]:
        def add(provider: type[LLMProvider]) -> type[LLMProvider]:
            cls._registry[key] = provider
            return provider

        return add

    @classmethod
    def create(cls, settings: Settings) -> LLMProvider:
        try:
            return cls._registry[settings.llm_provider](settings)
        except KeyError:
            known = ", ".join(sorted(cls._registry))
            raise ValueError(
                f"unknown llm_provider {settings.llm_provider!r}; use: {known}"
            ) from None


@ProviderFactory.register("rule")
class RuleProvider(LLMProvider):
    """Marker for deterministic ranking; the agent never sends it a prompt."""

    name = "rule"

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResult:
        raise NotImplementedError("the rule provider does not call a model")


class _HttpProvider(LLMProvider):
    default_url = ""
    default_model = ""

    def _config(self, need_key: bool) -> tuple[str, str, str]:
        url = self.settings.llm_base_url or self.default_url
        model = self.settings.llm_model or self.default_model
        key = self.settings.llm_api_key.get_secret_value() if self.settings.llm_api_key else ""
        if not model:
            raise RuntimeError("set WG_LLM_MODEL for this provider")
        if need_key and not key:
            raise RuntimeError("set WG_LLM_API_KEY for this provider")
        return url.rstrip("/"), model, key

    async def _post(self, url: str, headers: dict[str, str], body: dict[str, Any]) -> Any:
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(url, headers=headers, json=body)
            response.raise_for_status()
            return response.json()


@ProviderFactory.register("openai")
class OpenAIProvider(_HttpProvider):
    name = "openai"
    default_url = "https://api.openai.com/v1"
    need_key = True

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResult:
        url, model, key = self._config(self.need_key)
        body: dict[str, Any] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }
        if tools:
            body["tools"] = [
                {"type": "function", "function": {"name": t.name, "description": t.description,
                                                  "parameters": t.parameters}}
                for t in tools
            ]  # fmt: skip
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        data = await self._post(f"{url}/chat/completions", headers, body)
        return self._result(data["choices"][0]["message"].get("content") or "", response_model)


@ProviderFactory.register("local")
class LocalProvider(OpenAIProvider):
    """Ollama's OpenAI-compatible endpoint."""

    name = "local"
    default_url = "http://localhost:11434/v1"
    default_model = "llama3.2:3b"
    need_key = False


@ProviderFactory.register("anthropic")
class AnthropicProvider(_HttpProvider):
    name = "anthropic"
    default_url = "https://api.anthropic.com/v1"
    default_model = "claude-sonnet-5-6"

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResult:
        url, model, key = self._config(need_key=True)
        body: dict[str, Any] = {
            "model": model,
            "max_tokens": 2000,
            "system": "\n".join(m.content for m in messages if m.role == "system"),
            "messages": [
                {"role": m.role, "content": m.content} for m in messages if m.role != "system"
            ],
        }
        if tools:
            body["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in tools
            ]
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
        data = await self._post(f"{url}/messages", headers, body)
        text = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
        return self._result(text, response_model)
