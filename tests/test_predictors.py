from __future__ import annotations

import json
import math
from datetime import date
from typing import Any

import httpx
import pytest

from amnesia.predictors import (
    FakeDistractedModel,
    FakeHonestModel,
    FakeLeakyModel,
    LabelParser,
    NumberParser,
    Ollama,
    OpenAICompatible,
    RegexParser,
    bind,
    get_parser,
)

PROMPT = "Rate the sentiment of this headline from -1 to 1 ({date}): {text}"


def chat_reply(content: str, **extra: Any) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content, **extra.pop("message", {})}
    return {
        "choices": [{"message": msg}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 2, **extra.pop("usage", {})},
    }


class Recorder:
    def __init__(self, *responses: httpx.Response) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.responses.pop(0)


def oa(rec: Recorder, **kw: Any) -> OpenAICompatible:
    return OpenAICompatible(
        "https://llm.example/v1",
        "test-model",
        PROMPT,
        api_key="sk-test",
        client=httpx.Client(transport=httpx.MockTransport(rec)),
        sleep=lambda s: None,
        **kw,
    )


# ------------------------------------------------------------------ parsers


@pytest.mark.parametrize(
    ("text", "value"),
    [("0.7", 0.7), ("Score: -0.25.", -0.25), ("<think>maybe 5</think> 0.3", 0.3), ("none", None)],
)
def test_number_parser(text: str, value: float | None) -> None:
    got = NumberParser()(text)
    assert math.isnan(got) if value is None else got == value


def test_number_parser_clips() -> None:
    assert NumberParser(lo=-1, hi=1)("5") == 1


def test_label_parser_takes_earliest_label() -> None:
    assert LabelParser()("Negative, though partly positive") == -1
    assert math.isnan(LabelParser()("unclear"))


def test_regex_parser_and_lookup() -> None:
    assert RegexParser(r"score=(\S+)")("score=0.4 ok") == 0.4
    assert isinstance(get_parser("label"), LabelParser)
    assert isinstance(get_parser("regex:(\\d)"), RegexParser)
    with pytest.raises(ValueError, match="unknown parser"):
        get_parser("vibes")


# ------------------------------------------------------------------ OpenAI-compatible


def test_openai_request_and_parse() -> None:
    rec = Recorder(httpx.Response(200, json=chat_reply("0.6")))
    p = oa(rec).predict_with_usage("Acme beats", date(2024, 1, 2))
    assert p.value == 0.6
    assert (p.tokens_in, p.tokens_out) == (20, 2)
    req = rec.requests[0]
    assert req.url == "https://llm.example/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer sk-test"
    body = json.loads(req.content)
    assert body["temperature"] == 0
    assert body["max_tokens"] == 16
    assert body["messages"][-1]["content"] == (
        "Rate the sentiment of this headline from -1 to 1 (2024-01-02): Acme beats"
    )


def test_openai_without_date_says_unknown() -> None:
    rec = Recorder(httpx.Response(200, json=chat_reply("0")))
    oa(rec).predict("x")
    assert "an unknown date" in json.loads(rec.requests[0].content)["messages"][-1]["content"]


def test_openai_retries_429_then_succeeds() -> None:
    rec = Recorder(
        httpx.Response(429, headers={"retry-after": "1"}),
        httpx.Response(503),
        httpx.Response(200, json=chat_reply("0.1")),
    )
    assert oa(rec).predict("x") == 0.1
    assert len(rec.requests) == 3


def test_openai_does_not_retry_auth_errors() -> None:
    rec = Recorder(httpx.Response(401, json={"error": "bad key"}))
    with pytest.raises(httpx.HTTPStatusError, match="401"):
        oa(rec).predict("x")
    assert len(rec.requests) == 1


def test_openai_parse_failure_is_nan_and_warned() -> None:
    rec = Recorder(httpx.Response(200, json=chat_reply("I cannot say")))
    model = oa(rec)
    with pytest.warns(UserWarning, match="could not parse"):
        assert math.isnan(model.predict("x"))
    assert model.get_warnings()


@pytest.mark.parametrize(
    "reply",
    [
        chat_reply("0.2", usage={"completion_tokens_details": {"reasoning_tokens": 900}}),
        chat_reply("0.2", message={"reasoning_content": "let me think"}),
        chat_reply("<think>hmm</think>0.2"),
    ],
)
def test_openai_detects_reasoning(reply: dict[str, Any]) -> None:
    model = oa(Recorder(httpx.Response(200, json=reply)))
    with pytest.warns(UserWarning, match="reasoning"):
        assert model.predict("x") == 0.2


def test_openai_fingerprint_changes_with_prompt() -> None:
    a = oa(Recorder()).fingerprint()
    b = OpenAICompatible("https://llm.example/v1", "test-model", "Other {text}").fingerprint()
    assert a != b
    assert a == oa(Recorder()).fingerprint()


def test_prompt_needs_text_placeholder() -> None:
    with pytest.raises(ValueError, match=r"\{text\}"):
        OpenAICompatible("https://x", "m", "no placeholder")


def test_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MY_KEY", "sk-env")
    rec = Recorder(httpx.Response(200, json=chat_reply("1")))
    model = OpenAICompatible(
        "https://llm.example/v1",
        "m",
        "{text}",
        api_key_env="MY_KEY",
        client=httpx.Client(transport=httpx.MockTransport(rec)),
    )
    model.predict("x")
    assert rec.requests[0].headers["authorization"] == "Bearer sk-env"


# ------------------------------------------------------------------ Ollama


def test_ollama_request_and_parse() -> None:
    rec = Recorder(
        httpx.Response(200, json={"response": "0.4", "prompt_eval_count": 30, "eval_count": 3})
    )
    model = Ollama(
        "llama3.2",
        PROMPT,
        client=httpx.Client(transport=httpx.MockTransport(rec)),
        sleep=lambda s: None,
    )
    p = model.predict_with_usage("Acme beats", None)
    assert (p.value, p.tokens_in, p.tokens_out) == (0.4, 30, 3)
    body = json.loads(rec.requests[0].content)
    assert rec.requests[0].url == "http://localhost:11434/api/generate"
    assert body["stream"] is False
    assert body["options"] == {"temperature": 0.0, "num_predict": 16, "seed": 0, "num_ctx": 2048}
    assert body["think"] is False
    assert model.is_free


def test_ollama_thinking_warns() -> None:
    rec = Recorder(httpx.Response(200, json={"response": "0.1", "thinking": "..."}))
    model = Ollama("qwen3", "{text}", client=httpx.Client(transport=httpx.MockTransport(rec)))
    with pytest.warns(UserWarning, match="reasoning"):
        model.predict("x")


# ------------------------------------------------------------------ bind & fakes


def test_bind_bare_callables() -> None:
    one = bind(lambda text: 1.0)
    two = bind(lambda text, d: 2.0 if d else 3.0)
    assert one.call("x", date(2024, 1, 1)).value == 1.0
    assert two.call("x", date(2024, 1, 1)).value == 2.0
    assert two.call("x", None).value == 3.0
    assert one.fingerprint is None
    assert bind(lambda t: 0.0, cache_id="v1").fingerprint == "user:v1"
    with pytest.raises(TypeError):
        bind(42)


def test_bind_non_numeric_output_is_nan() -> None:
    assert math.isnan(bind(lambda t: "n/a").call("x", None).value)


def test_fakes(demo_df: Any) -> None:
    honest = FakeHonestModel()
    assert honest.predict("Acme beats estimates and raises guidance") == 2
    assert honest.predict("Acme misses estimates") == -1

    distracted = FakeDistractedModel.from_dataset(demo_df)
    row = demo_df.iloc[0]
    assert distracted.company_in(row.text) in (row.entity, None)

    leaky = FakeLeakyModel.from_dataset(demo_df)
    pre = demo_df[demo_df.date < date(2024, 6, 1)]
    hits = sum(
        leaky.predict(r.text, r.date) != distracted.predict(r.text, r.date)
        for r in pre.itertuples()
    )
    assert hits > 0.4 * len(pre)  # remembers most pre-cutoff events it can identify
    post = demo_df[demo_df.date > date(2025, 1, 1)]
    assert all(
        leaky.predict(r.text, r.date) == distracted.predict(r.text, r.date)
        for r in post.itertuples()
    )
    # without a date there is nothing to look up (unless the text spells one out)
    r = pre.iloc[0]
    assert leaky.predict("Company X beats estimates", r.date) == honest.predict(
        "Company X beats estimates"
    )
