"""Which environment key an ``api:`` model sends, by host."""
from __future__ import annotations

import pytest

from auditkit.model.api_gen import APIModel

OPENAI = "https://api.openai.com/v1"
LOCAL = "http://localhost:8000/v1"


@pytest.mark.parametrize("base,env,sent", [
    (OPENAI, {"API_KEY": "my-vllm-key"}, None),
    (OPENAI, {"API_KEY": "my-vllm-key", "OPENAI_API_KEY": "sk-real"}, "sk-real"),
    (OPENAI, {"API_KEY": "sk-only-key"}, "sk-only-key"),
    (OPENAI, {"OPENAI_API_KEY": "sk-real"}, "sk-real"),
    (LOCAL, {"API_KEY": "my-vllm-key", "OPENAI_API_KEY": "sk-real"}, "my-vllm-key"),
    (LOCAL, {"OPENAI_API_KEY": "sk-real"}, None),
])
def test_env_key_by_host(monkeypatch, base, env, sent):
    for var in ("API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    assert APIModel(api_base=base)._api_key == sent
    assert APIModel(api_base=base, api_key="explicit")._api_key == "explicit"
