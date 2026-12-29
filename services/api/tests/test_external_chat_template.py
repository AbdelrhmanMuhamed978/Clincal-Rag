import asyncio
from types import SimpleNamespace

from app.services import inference


class _Resp:
    def __init__(self, status, payload=None, text=""):
        self.status_code = status
        self._payload = payload or {}
        self.text = text

    def json(self):
        return self._payload


class _FakeClient:
    payloads = []
    calls = 0

    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def post(self, url, headers=None, json=None):
        _FakeClient.calls += 1
        _FakeClient.payloads.append(dict(json))
        if "chat_template_kwargs" in json:
            return _Resp(
                400,
                text='{"error":{"message":"property \'chat_template_kwargs\' is unsupported"}}',
            )
        return _Resp(
            200,
            {
                "model": json.get("model"),
                "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 1, "prompt_tokens": 3},
            },
        )


def test_chat_template_kwargs_400_falls_back_without_it(monkeypatch):
    _FakeClient.payloads = []
    _FakeClient.calls = 0
    monkeypatch.setattr(inference.httpx, "AsyncClient", _FakeClient)
    fake_settings = SimpleNamespace(
        external_llm_session="",
        external_llm_disable_thinking=True,
    )
    monkeypatch.setattr(inference, "get_settings", lambda: fake_settings)
    provider = inference.ExternalLLMProvider(
        base_url="https://example.invalid/v1",
        api_key="k",
        default_model="medgemma-2",
        timeout=30,
        max_tokens=4096,
        session="s",
    )
    meta = {}
    out = asyncio.run(
        provider.generate("hello", 100, model="medgemma-2", meta=meta)
    )
    assert out == "OK"
    assert _FakeClient.calls == 2
    assert "chat_template_kwargs" in _FakeClient.payloads[0]
    assert "chat_template_kwargs" not in _FakeClient.payloads[1]
    assert meta["chat_template_kwargs_fallback"] is True
    assert meta["model"] == "medgemma-2"


def test_external_payload_uses_requested_max_tokens_without_inflation():
    from app.services.inference import build_external_payload

    payload = build_external_payload(
        model="qwen/qwen3.8-27b",
        prompt="plan",
        max_tokens=800,
        temperature=0.0,
        reasoning_effort=None,
        disable_thinking=False,
        max_tokens_cap=4096,
    )
    assert payload["max_tokens"] == 800
    capped = build_external_payload(
        model="m",
        prompt="p",
        max_tokens=9000,
        temperature=0.0,
        reasoning_effort=None,
        disable_thinking=False,
        max_tokens_cap=4096,
    )
    assert capped["max_tokens"] == 4096
