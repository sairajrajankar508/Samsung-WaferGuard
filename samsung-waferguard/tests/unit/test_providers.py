import pytest
from pydantic import BaseModel

from waferguard.agent.providers.factory import (
    Message,
    ProviderFactory,
    ToolSpec,
    extract_json,
)
from waferguard.config import Settings


class Answer(BaseModel):
    value: int


@pytest.mark.parametrize(
    "name,reply",
    [
        ("openai", {"choices": [{"message": {"content": 'x {"value": 3}'}}]}),
        ("local", {"choices": [{"message": {"content": '{"value": 3}'}}]}),
        ("anthropic", {"content": [{"type": "text", "text": '{"value": 3}'}]}),
    ],
)
async def test_http_providers(name: str, reply: dict) -> None:
    provider = ProviderFactory.create(Settings(llm_provider=name, llm_api_key="k", llm_model="m"))
    sent = {}

    async def post(url, headers, body):
        sent.update(url=url, body=body)
        return reply

    provider._post = post  # type: ignore[method-assign]
    tool = ToolSpec("t", "d", {"type": "object"})
    result = await provider.complete([Message("system", "s"), Message("user", "u")], [tool], Answer)
    assert result.parsed == Answer(value=3) and sent["body"]["tools"]
    assert (await provider.complete([Message("user", "u")], [])).parsed is None


async def test_config_errors() -> None:
    with pytest.raises(RuntimeError):
        await ProviderFactory.create(Settings(llm_provider="anthropic", llm_api_key=None)).complete(
            [], []
        )
    with pytest.raises(NotImplementedError):
        await ProviderFactory.create(Settings(llm_provider="rule")).complete([], [])
    with pytest.raises(ValueError):
        extract_json("no json")
