"""LLM-as-a-judge evaluation through an OpenAI-compatible Chat Completions
API (Mistral API by default; see docs.mistral.ai/inference/conversations).

The judge sees BOTH the artificial-language token stream and the realized
Japanese sentence, plus a compact rendering of the v0.2 language spec, and
scores three criteria (1-5 each) plus a free comment, returned as JSON
(response_format json_object):

- naturalness:            the Japanese sentence as daily-conversation Japanese
- meaning_correspondence: whether the Japanese expresses the token stream's
                          meaning per the spec
- domain_appropriateness: whether the content fits the target domain
                          (food/drink, daily actions, hobbies, travel,
                          family/pets)

The judge score evaluates the whole pipeline (language design + model +
realizer), not the model alone; the rule-based metrics carry the
model-only signal. Every report records the judge model, endpoint,
temperature and the full system prompt for reproducibility.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, replace

from ..lang.lexicon import (
    ADJ_COMPAT,
    ADJECTIVES,
    ADVERBS,
    COUNTER_COMPAT,
    COUNTERS,
    NOUNS,
    TIME_ORIENTATION,
    TIME_WORDS,
    VERBS,
    VERB_SLOTS,
)

DEFAULT_ENDPOINT = "https://api.mistral.ai/v1/chat/completions"

CRITERIA: tuple[str, ...] = (
    "naturalness",
    "meaning_correspondence",
    "domain_appropriateness",
)


class JudgeError(RuntimeError):
    """Raised when the judge API is not configured."""


def render_language_spec() -> str:
    """Compact human-readable rendering of the v0.2 spec for the judge."""
    adj_compat = "、".join(
        f"{key}={'/'.join(sorted(cats))}" for key, cats in ADJ_COMPAT.items()
    )
    counter_compat = "、".join(
        f"{key}={'/'.join(sorted(nouns))}"
        for key, nouns in COUNTER_COMPAT.items()
        if nouns
    )
    lines = [
        "人工言語v0.2の仕様:",
        "トークン文法（2種類の文）:",
        "  動詞文 := @decl|@int @plain|@polite @past|@nonpast @pos|@neg"
        " スロット* (@adv adv:<副詞キー>)? @v v:<動詞キー> @end",
        "  述語文 := @decl|@int @plain|@polite @past|@nonpast @pos|@neg"
        " (@time time:<キー>)? @topic n:<名詞キー> @pred a:<形容詞キー> @end",
        "スロットは固定順: @time time:<キー> / @loc [修飾] n:<キー>"
        " / @goal [修飾] n:<キー> / @with [修飾] n:<キー>"
        " / @obj [修飾] n:<キー> [num:<1..10> c:<助数詞キー>]",
        "修飾は a:<形容詞キー> をフィラーの直前に置く"
        "（@loc/@goal/@with/@obj で可）。",
        "副詞スロット @adv adv:<キー> は @v の直前・最大1個。",
        "未知語は @x_beg uk:<カタカナ1文字>+ @x_end で綴る。",
        "",
        "動詞（キー=日本語辞書形）:",
        "、".join(f"{v.key}={v.japanese}" for v in VERBS),
        "",
        "名詞（キー=日本語、カテゴリ）:",
        "、".join(f"{n.key}={n.japanese}({n.category})" for n in NOUNS),
        "",
        "時間表現（キー=日本語、時制の向き: past/future/neutral）:",
        "、".join(
            f"{t.key}={t.japanese}({TIME_ORIENTATION[t.key]})" for t in TIME_WORDS
        ),
        "",
        "形容詞（キー=日本語、活用: i/na）:",
        "、".join(f"{a.key}={a.japanese}({a.conjugation})" for a in ADJECTIVES),
        "",
        "副詞（キー=日本語）:",
        "、".join(f"{a.key}={a.japanese}" for a in ADVERBS),
        "",
        "助数詞（キー=表記、<数字><助数詞> で実現）:",
        "、".join(f"{c.key}={c.japanese}" for c in COUNTERS),
        "",
        "意味制約:",
        "- 各動詞が取れるスロット（time は全動詞で可）: "
        + "、".join(f"{v}={','.join(s)}" for v, s in VERB_SLOTS.items()),
        "- @obj のフィラーは動詞ごとに制限される"
        "（例: drink は飲み物のみ、read は book/letter のみ）",
        "- 時間表現の向きが past なら時制は @past、future なら @nonpast"
        " でなければならない（neutral は両方可）",
        "- 形容詞が修飾・述語にできる名詞のカテゴリ: " + adj_compat,
        "- 助数詞が数えられる名詞（@obj のみ）: " + counter_compat,
        "- 述語文は @topic の名詞＋@pred の形容詞で「〜は/が ＋ 形容詞」の"
        " 意味を表す（time スロットのみ併用可）",
    ]
    return "\n".join(lines)


def build_system_prompt() -> str:
    """System prompt: role, spec, criteria, and the required JSON format."""
    return (
        "あなたは小さな実験的言語モデルの出力を評価する審査員です。\n"
        "モデルは「人工言語v0.2」という人工言語のトークン列を生成し、"
        "規則ベースの変換器がそれを日本語文に変換します。\n"
        "以下に人工言語の仕様を示します。\n\n"
        + render_language_spec()
        + "\n\n各サンプルについて、トークン列とそれに対応する日本語文の"
        "両方を見て、次の3基準を1〜5の整数で評価してください。\n"
        "- naturalness: 日本語文が日常会話の日本語として自然か"
        "（5=非常に自然、1=不自然）\n"
        "- meaning_correspondence: 日本語文がトークン列の表す意味を"
        "仕様に照らして正しく表現しているか"
        "（5=完全に一致、1=意味が一致しない）\n"
        "- domain_appropriateness: 内容が対象ドメイン"
        "（食べ物・飲み物・日常の動作・趣味・旅行・家族やペットに"
        "関する日常会話）として妥当か"
        "（5=十分に妥当、1=ドメイン外や不自然な組み合わせ）\n"
        "必ず次のJSONオブジェクトのみを返してください: "
        '{"naturalness": 1-5, "meaning_correspondence": 1-5, '
        '"domain_appropriateness": 1-5, "comment": "短いコメント"}'
    )


def build_user_prompt(tokens: list[str], japanese: str) -> str:
    """User prompt for one sample: both the token stream and the Japanese."""
    return (
        "トークン列: " + " ".join(tokens) + "\n"
        "日本語文: " + japanese + "\n"
        "上記のJSON形式で評価してください。"
    )


def _urllib_transport(payload: dict, endpoint: str, api_key: str) -> dict:
    """Default transport: POST the payload to the chat completions endpoint."""
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        # Include the response body so rejections (e.g. unsupported
        # parameters for a given model) are diagnosable from the report.
        body = e.read().decode("utf-8", errors="replace")[:500]
        raise JudgeError(f"HTTP {e.code} from judge endpoint: {body}") from e


def _extract_text_content(message: dict) -> str:
    """Extract the assistant's final text from a chat-completion message.

    Plain models return `content` as a string; reasoning models return it
    as a list of chunks (thinking + text). Only text chunks are kept.
    """
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for chunk in content:
            if isinstance(chunk, dict) and chunk.get("type") == "text":
                text = chunk.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    raise JudgeError(
        f"unsupported message content type: {type(content).__name__}"
    )


@dataclass(frozen=True)
class JudgeSettings:
    """Judge model configuration; recorded verbatim in eval reports."""

    model: str
    endpoint: str = DEFAULT_ENDPOINT
    temperature: float = 0.0
    max_tokens: int = 512
    #: Passed through as the chat-completions `reasoning_effort` parameter
    #: when set (e.g. "low" for reasoning models).
    reasoning_effort: str | None = None


def _parse_scores(content: str) -> dict:
    """Validate and normalize one judge response's JSON content."""
    data = json.loads(content)
    scores: dict = {}
    for criterion in CRITERIA:
        score = int(data[criterion])  # KeyError/ValueError propagate to caller
        if not 1 <= score <= 5:
            raise ValueError(f"{criterion} out of range: {score}")
        scores[criterion] = score
    scores["comment"] = str(data.get("comment", ""))
    return scores


class MistralJudge:
    """Chat-completions judge client with an injectable transport (for tests)."""

    def __init__(
        self,
        settings: JudgeSettings,
        api_key: str | None = None,
        transport=None,
    ) -> None:
        self.settings = settings
        self.api_key = (
            api_key if api_key is not None else os.environ.get("MISTRAL_API_KEY")
        )
        if not self.api_key:
            raise JudgeError(
                "judge API key not found: set MISTRAL_API_KEY or pass api_key"
            )
        self.transport = transport or _urllib_transport
        self.system_prompt = build_system_prompt()

    def evaluate(self, samples: list[tuple[list[str], str]]) -> dict:
        """Judge (tokens, japanese) pairs; returns per-sample results + means."""
        per_sample: list[dict] = []
        for tokens, japanese in samples:
            payload = {
                "model": self.settings.model,
                "messages": [
                    {"role": "system", "content": self.system_prompt},
                    {
                        "role": "user",
                        "content": build_user_prompt(tokens, japanese),
                    },
                ],
                "response_format": {"type": "json_object"},
                "temperature": self.settings.temperature,
                "max_tokens": self.settings.max_tokens,
            }
            if self.settings.reasoning_effort is not None:
                payload["reasoning_effort"] = self.settings.reasoning_effort
            try:
                response = self.transport(
                    payload, self.settings.endpoint, self.api_key
                )
                message = response["choices"][0]["message"]
                content = _extract_text_content(message)
                scores = _parse_scores(content)
                per_sample.append(
                    {
                        "ok": True,
                        "tokens": tokens,
                        "japanese": japanese,
                        **scores,
                    }
                )
            except Exception as e:  # transport, API, or response-parse failure
                # Never record the API key in a report, even if an error
                # message were to echo it back.
                message = str(e)
                if self.api_key:
                    message = message.replace(self.api_key, "<redacted>")
                per_sample.append(
                    {
                        "ok": False,
                        "tokens": tokens,
                        "japanese": japanese,
                        "error": message,
                    }
                )
        ok = [r for r in per_sample if r["ok"]]
        means = {
            criterion: (sum(r[criterion] for r in ok) / len(ok)) if ok else None
            for criterion in CRITERIA
        }
        return {
            "model": self.settings.model,
            "endpoint": self.settings.endpoint,
            "temperature": self.settings.temperature,
            "reasoning_effort": self.settings.reasoning_effort,
            "system_prompt": self.system_prompt,
            "num_samples": len(samples),
            "success_rate": len(ok) / len(samples) if samples else 0.0,
            "means": means,
            "samples": per_sample,
        }


def _attempt_summary(result: dict) -> dict:
    errors = [s["error"] for s in result["samples"] if not s["ok"]]
    return {
        "model": result["model"],
        "reasoning_effort": result["reasoning_effort"],
        "success_rate": result["success_rate"],
        "first_error": errors[0] if errors else None,
    }


def evaluate_with_fallback(
    samples: list[tuple[list[str], str]],
    settings: JudgeSettings,
    fallback_model: str | None,
    api_key: str | None = None,
    transport=None,
) -> dict:
    """Judge with `settings`, retrying with a fallback model on total failure.

    Retry policy: if every primary sample fails and a fallback model is
    given, retry with the fallback model; if that also fails entirely and
    `reasoning_effort` was set, retry the fallback once more without it
    (some models reject the parameter). Partial success never triggers a
    retry. Every attempt is recorded in `attempts`, and the result records
    which model actually produced the scores (`fallback_used`).
    Transport and api_key are injectable for tests; the CLI uses defaults.
    """
    attempts: list[dict] = []
    result = MistralJudge(
        settings, api_key=api_key, transport=transport
    ).evaluate(samples)
    attempts.append(_attempt_summary(result))
    if (
        fallback_model
        and result["num_samples"] > 0
        and result["success_rate"] == 0.0
    ):
        fallback_settings = replace(settings, model=fallback_model)
        result = MistralJudge(
            fallback_settings, api_key=api_key, transport=transport
        ).evaluate(samples)
        attempts.append(_attempt_summary(result))
        if result["success_rate"] == 0.0 and fallback_settings.reasoning_effort:
            no_effort = replace(fallback_settings, reasoning_effort=None)
            result = MistralJudge(
                no_effort, api_key=api_key, transport=transport
            ).evaluate(samples)
            attempts.append(_attempt_summary(result))
    result["attempts"] = attempts
    result["requested_model"] = settings.model
    result["fallback_model"] = fallback_model
    result["fallback_used"] = result["model"] != settings.model
    return result
