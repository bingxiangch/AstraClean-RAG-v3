import pytest

from research.llm import (
    LLMConfigurationError,
    OpenAICompatibleAdapter,
    extract_json_object,
    resolve_adapter_from_env,
)


def test_extract_json_object_handles_fences():
    assert extract_json_object('```json\n{"repair":"AL"}\n```') == {"repair": "AL"}
    with pytest.raises(ValueError):
        extract_json_object("not json")


def test_local_profile_uses_json_mode_by_default(monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("LOCAL_SMALL_MODEL", "qwen2.5:3b-instruct")
    monkeypatch.delenv("LLM_JSON_MODE", raising=False)
    adapter = resolve_adapter_from_env("local_small")
    assert isinstance(adapter, OpenAICompatibleAdapter)
    assert adapter.json_mode is True

    monkeypatch.setenv("LLM_JSON_MODE", "0")
    adapter = resolve_adapter_from_env("local_small")
    assert adapter.json_mode is False


def test_unconfigured_local_profile_raises(monkeypatch):
    monkeypatch.delenv("LOCAL_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LOCAL_SMALL_MODEL", raising=False)
    with pytest.raises(LLMConfigurationError):
        resolve_adapter_from_env("local_small")


def test_strong_deepseek_disables_thinking_and_uses_json_mode(monkeypatch):
    monkeypatch.setenv("STRONG_MODEL", "deepseek-v4-flash")
    monkeypatch.setenv("STRONG_LLM_API_KEY", "test-key")
    monkeypatch.setenv("STRONG_LLM_BASE_URL", "https://api.deepseek.com")
    monkeypatch.delenv("LLM_JSON_MODE", raising=False)
    monkeypatch.delenv("STRONG_LLM_EXTRA_BODY", raising=False)

    adapter = resolve_adapter_from_env("strong")

    assert isinstance(adapter, OpenAICompatibleAdapter)
    assert adapter.json_mode is True
    assert adapter.extra_body == {"thinking": {"type": "disabled"}}


def test_strong_extra_body_override(monkeypatch):
    monkeypatch.setenv("STRONG_MODEL", "deepseek-v4-flash")
    monkeypatch.setenv("STRONG_LLM_API_KEY", "test-key")
    monkeypatch.setenv("STRONG_LLM_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setenv("STRONG_LLM_EXTRA_BODY", '{"thinking": {"type": "enabled"}}')

    adapter = resolve_adapter_from_env("strong")

    assert adapter.extra_body == {"thinking": {"type": "enabled"}}

    monkeypatch.setenv("STRONG_LLM_EXTRA_BODY", "[]")
    with pytest.raises(LLMConfigurationError):
        resolve_adapter_from_env("strong")
