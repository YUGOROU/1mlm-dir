"""Tests for the LLM-as-a-judge client (transport is always faked)."""

from __future__ import annotations

import json

import pytest

from m1_japanese_lm.eval.judge import (
    CRITERIA,
    JudgeError,
    JudgeSettings,
    MistralJudge,
    build_system_prompt,
    build_user_prompt,
    evaluate_with_fallback,
    render_language_spec,
)

_GOOD_CONTENT = json.dumps(
    {
        "naturalness": 4,
        "meaning_correspondence": 5,
        "domain_appropriateness": 3,
        "comment": "おおむね自然",
    }
)


def _fake_transport(content: str, captured: dict | None = None):
    def transport(payload: dict, endpoint: str, api_key: str) -> dict:
        if captured is not None:
            captured["payload"] = payload
            captured["endpoint"] = endpoint
            captured["api_key"] = api_key
        return {"choices": [{"message": {"content": content}}]}

    return transport


def test_language_spec_renders_lexicon() -> None:
    spec = render_language_spec()
    assert "飲む" in spec  # verb surface forms
    assert "時間表現" in spec
    assert "@decl" in spec  # token grammar
    assert "past" in spec  # time orientation


def test_system_prompt_states_criteria_and_json_format() -> None:
    prompt = build_system_prompt()
    for criterion in CRITERIA:
        assert criterion in prompt
    assert "JSON" in prompt


def test_user_prompt_contains_tokens_and_japanese() -> None:
    prompt = build_user_prompt(["@decl", "@end"], "行く。")
    assert "@decl @end" in prompt
    assert "行く。" in prompt


def test_judge_aggregates_scores() -> None:
    judge = MistralJudge(
        JudgeSettings(model="test-model"),
        api_key="test-key",
        transport=_fake_transport(_GOOD_CONTENT),
    )
    result = judge.evaluate([(["@decl"], "文。"), (["@int"], "文か。")])
    assert result["success_rate"] == 1.0
    assert result["means"] == {
        "naturalness": 4.0,
        "meaning_correspondence": 5.0,
        "domain_appropriateness": 3.0,
    }
    assert result["model"] == "test-model"
    assert result["system_prompt"] == build_system_prompt()


def test_judge_payload_uses_json_mode_and_records_settings() -> None:
    captured: dict = {}
    judge = MistralJudge(
        JudgeSettings(model="m", temperature=0.0),
        api_key="k",
        transport=_fake_transport(_GOOD_CONTENT, captured),
    )
    judge.evaluate([(["@decl"], "文。")])
    payload = captured["payload"]
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["temperature"] == 0.0
    assert payload["messages"][0]["role"] == "system"
    assert "人工言語" in payload["messages"][0]["content"]
    assert payload["messages"][1]["role"] == "user"
    assert captured["api_key"] == "k"


def test_judge_records_malformed_response_as_error() -> None:
    judge = MistralJudge(
        JudgeSettings(model="m"),
        api_key="k",
        transport=_fake_transport("this is not json"),
    )
    result = judge.evaluate([(["@decl"], "文。")])
    assert result["success_rate"] == 0.0
    assert result["means"]["naturalness"] is None
    assert result["samples"][0]["ok"] is False
    assert "error" in result["samples"][0]


def test_judge_records_out_of_range_score_as_error() -> None:
    content = json.dumps(
        {"naturalness": 9, "meaning_correspondence": 5, "domain_appropriateness": 3}
    )
    judge = MistralJudge(
        JudgeSettings(model="m"), api_key="k", transport=_fake_transport(content)
    )
    result = judge.evaluate([(["@decl"], "文。")])
    assert result["success_rate"] == 0.0


def test_judge_records_transport_failure_as_error() -> None:
    def failing_transport(payload: dict, endpoint: str, api_key: str) -> dict:
        raise OSError("connection refused")

    judge = MistralJudge(
        JudgeSettings(model="m"), api_key="k", transport=failing_transport
    )
    result = judge.evaluate([(["@decl"], "文。")])
    assert result["success_rate"] == 0.0
    assert "connection refused" in result["samples"][0]["error"]


def test_judge_redacts_api_key_from_recorded_errors() -> None:
    def leaking_transport(payload: dict, endpoint: str, api_key: str) -> dict:
        raise OSError(f"request failed for key {api_key}")

    judge = MistralJudge(
        JudgeSettings(model="m"), api_key="secret-key", transport=leaking_transport
    )
    result = judge.evaluate([(["@decl"], "文。")])
    error = result["samples"][0]["error"]
    assert "secret-key" not in error
    assert "<redacted>" in error


def test_judge_passes_reasoning_effort_when_set() -> None:
    captured: dict = {}
    judge = MistralJudge(
        JudgeSettings(model="m", reasoning_effort="low"),
        api_key="k",
        transport=_fake_transport(_GOOD_CONTENT, captured),
    )
    judge.evaluate([(["@decl"], "文。")])
    assert captured["payload"]["reasoning_effort"] == "low"


def test_judge_omits_reasoning_effort_when_unset() -> None:
    captured: dict = {}
    judge = MistralJudge(
        JudgeSettings(model="m"),
        api_key="k",
        transport=_fake_transport(_GOOD_CONTENT, captured),
    )
    judge.evaluate([(["@decl"], "文。")])
    assert "reasoning_effort" not in captured["payload"]


def test_fallback_runs_when_primary_fails_entirely() -> None:
    calls: list[str] = []

    def transport(payload: dict, endpoint: str, api_key: str) -> dict:
        calls.append(payload["model"])
        if payload["model"] == "primary":
            raise OSError("model not found")
        return {"choices": [{"message": {"content": _GOOD_CONTENT}}]}

    result = evaluate_with_fallback(
        [(["@decl"], "文。")],
        JudgeSettings(model="primary"),
        fallback_model="fallback",
        api_key="k",
        transport=transport,
    )
    assert calls == ["primary", "fallback"]
    assert result["model"] == "fallback"
    assert result["fallback_used"] is True
    assert result["requested_model"] == "primary"
    assert result["success_rate"] == 1.0
    assert [a["model"] for a in result["attempts"]] == ["primary", "fallback"]
    assert result["attempts"][0]["success_rate"] == 0.0


def test_fallback_retries_without_reasoning_effort() -> None:
    calls: list[tuple[str, object]] = []

    def transport(payload: dict, endpoint: str, api_key: str) -> dict:
        calls.append((payload["model"], payload.get("reasoning_effort")))
        if payload["model"] == "primary":
            raise OSError("model not found")
        if payload.get("reasoning_effort") is not None:
            raise OSError("unsupported parameter reasoning_effort")
        return {"choices": [{"message": {"content": _GOOD_CONTENT}}]}

    result = evaluate_with_fallback(
        [(["@decl"], "文。")],
        JudgeSettings(model="primary", reasoning_effort="low"),
        fallback_model="fallback",
        api_key="k",
        transport=transport,
    )
    assert calls == [
        ("primary", "low"),
        ("fallback", "low"),
        ("fallback", None),
    ]
    assert result["model"] == "fallback"
    assert result["reasoning_effort"] is None
    assert result["success_rate"] == 1.0
    assert len(result["attempts"]) == 3


def test_fallback_not_used_when_primary_succeeds() -> None:
    calls: list[str] = []

    def transport(payload: dict, endpoint: str, api_key: str) -> dict:
        calls.append(payload["model"])
        return {"choices": [{"message": {"content": _GOOD_CONTENT}}]}

    result = evaluate_with_fallback(
        [(["@decl"], "文。")],
        JudgeSettings(model="primary"),
        fallback_model="fallback",
        api_key="k",
        transport=transport,
    )
    assert calls == ["primary"]
    assert result["fallback_used"] is False
    assert result["model"] == "primary"


def test_fallback_not_used_on_partial_success() -> None:
    calls: list[str] = []

    def transport(payload: dict, endpoint: str, api_key: str) -> dict:
        calls.append(payload["model"])
        if len(calls) == 1:
            raise OSError("transient")
        return {"choices": [{"message": {"content": _GOOD_CONTENT}}]}

    result = evaluate_with_fallback(
        [(["@decl"], "文。"), (["@int"], "文か。")],
        JudgeSettings(model="primary"),
        fallback_model="fallback",
        api_key="k",
        transport=transport,
    )
    assert calls == ["primary", "primary"]
    assert result["fallback_used"] is False
    assert result["success_rate"] == 0.5


def test_judge_extracts_text_from_reasoning_chunk_list() -> None:
    """Reasoning models return content as a list of thinking+text chunks."""
    content = [
        {"type": "thinking", "thinking": [{"type": "text", "text": "考える…"}]},
        {"type": "text", "text": _GOOD_CONTENT},
    ]
    judge = MistralJudge(
        JudgeSettings(model="m"),
        api_key="k",
        transport=_fake_transport(content),
    )
    result = judge.evaluate([(["@decl"], "文。")])
    assert result["success_rate"] == 1.0
    assert result["means"]["naturalness"] == 4.0


def test_judge_rejects_unsupported_content_type() -> None:
    judge = MistralJudge(
        JudgeSettings(model="m"),
        api_key="k",
        transport=_fake_transport({"unexpected": "shape"}),
    )
    result = judge.evaluate([(["@decl"], "文。")])
    assert result["success_rate"] == 0.0
    assert "unsupported message content type" in result["samples"][0]["error"]


def test_judge_requires_api_key(monkeypatch) -> None:
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    with pytest.raises(JudgeError):
        MistralJudge(JudgeSettings(model="m"))


def test_judge_reads_api_key_from_env(monkeypatch) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", "env-key")
    captured: dict = {}
    judge = MistralJudge(
        JudgeSettings(model="m"),
        transport=_fake_transport(_GOOD_CONTENT, captured),
    )
    judge.evaluate([(["@decl"], "文。")])
    assert captured["api_key"] == "env-key"
