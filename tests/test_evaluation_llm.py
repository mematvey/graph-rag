import json
from datetime import UTC, datetime

import httpx2
import openai
import pytest
from openai.types.chat import ChatCompletion

from graph_rag.evaluation.contracts import load_generation_log
from graph_rag.evaluation.generation import (
    ABSTAIN_TEXT,
    GenerationParams,
    answer_match,
    build_messages,
    cache_key,
    parse_answer,
    run_generation,
)
from graph_rag.evaluation.llm import (
    LLMClient,
    LLMSettings,
    RateLimiter,
    load_settings,
    parse_retry_after,
)

SECRET = "sk-test-secret-value"


def search_result(query_id, hits, context=(), *, abstain=False):
    return {
        "schema_version": 1,
        "query_id": query_id,
        "query": f"question {query_id}",
        "method": "vector",
        "config_id": "v-1",
        "hits": [{"doc_id": doc, "score": 1.0} for doc in hits],
        "context": [
            {
                "chunk_id": f"p:{doc[2:]}:0",
                "doc_id": doc,
                "url": f"https://news.example/{doc[2:]}",
                "title": doc,
                "published_at": "2023",
                "start": 0,
                "end": 1,
            }
            for doc in context
        ],
        "context_text": "" if abstain else f"[{hits[0]}] context",
        "graph_paths": [],
        "context_tokens_estimate": 0 if abstain else 10,
        "confidence": 0.4,
        "abstain": abstain,
        "latency_ms": 5.0,
    }


def completion(content="Answer: Yes\nSources: d:1, d:2", usage=(100, 5, 105), **message):
    data = {
        "id": "c",
        "object": "chat.completion",
        "created": 0,
        "model": "bonsai2-27b",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content, **message},
            }
        ],
    }
    if usage is not None:
        prompt, answer, total = usage
        data["usage"] = {
            "prompt_tokens": prompt,
            "completion_tokens": answer,
            "total_tokens": total,
        }
    return ChatCompletion.model_validate(data)


def status_error(cls, code, headers=None, text="failure"):
    request = httpx2.Request("POST", "https://gateway.example/v1/chat/completions")
    response = httpx2.Response(code, headers=headers or {}, request=request)
    return cls(text, response=response, body=None)


class FakeCreate:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class Clock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def settings(**overrides):
    return LLMSettings.model_validate(
        {"api_key": SECRET, "max_attempts": 3, "backoff_s": 2.0, **overrides}
    )


def mapping(value):
    assert isinstance(value, dict)
    return value


def client_with(create, clock=None, **overrides):
    clock = clock or Clock()
    limiter = RateLimiter(
        requests_per_minute=100, tokens_per_minute=10**9, clock=clock.time, sleep=clock.sleep
    )
    return LLMClient(
        settings(**overrides), create, limiter=limiter, sleep=clock.sleep, clock=clock.time
    )


MESSAGES = [{"role": "user", "content": "q"}]


def call(client):
    return client.complete(
        MESSAGES, max_tokens=64, temperature=0.0, extra_body={"x": 1}, estimated_tokens=10
    )


def test_success_records_usage_and_request_parameters():
    create = FakeCreate(completion())
    result = call(client_with(create))
    assert result.error is None
    assert result.text.startswith("Answer: Yes")
    assert result.usage.total_tokens == 105
    assert result.usage_unknown_calls == 0
    sent = create.calls[0]
    assert sent["model"] == "bonsai2-27b"
    assert sent["temperature"] == 0.0
    assert sent["max_tokens"] == 64
    assert sent["extra_body"] == {"x": 1}


def test_reasoning_is_stripped_and_flagged():
    create = FakeCreate(completion("<think>long</think>\nAnswer: No"))
    result = call(client_with(create))
    assert result.text == "Answer: No"
    assert result.reasoning_detected
    flagged = call(client_with(FakeCreate(completion("Answer: No", reasoning_content="hmm"))))
    assert flagged.reasoning_detected


def test_rate_limit_uses_retry_after_and_keeps_unknown_usage():
    clock = Clock()
    error = status_error(openai.RateLimitError, 429, {"retry-after": "7"})
    result = call(client_with(FakeCreate(error, completion()), clock))
    assert clock.sleeps == [7.0]
    assert [a.status for a in result.attempts] == ["rate_limited", "ok"]
    assert result.attempts[0].usage is None
    assert result.usage_unknown_calls == 1
    assert result.usage.total_tokens == 105


def test_client_error_is_not_retried_and_secret_is_redacted():
    error = status_error(openai.BadRequestError, 400, text=f"bad key {SECRET}")
    create = FakeCreate(error)
    result = call(client_with(create))
    assert len(create.calls) == 1
    assert result.error is not None
    assert SECRET not in result.error
    assert result.attempts[0].status == "client_error"


def test_timeouts_back_off_and_give_up():
    clock = Clock()
    request = httpx2.Request("POST", "https://gateway.example/v1/chat/completions")
    create = FakeCreate(*(openai.APITimeoutError(request) for _ in range(3)))
    result = call(client_with(create, clock))
    assert len(create.calls) == 3
    assert clock.sleeps == [2.0, 4.0]
    assert result.error is not None and "gave up" in result.error
    assert result.usage_unknown_calls == 3


def test_server_error_then_missing_usage():
    clock = Clock()
    error = status_error(openai.InternalServerError, 503)
    result = call(client_with(FakeCreate(error, completion(usage=None)), clock))
    assert result.error is None
    assert result.attempts[-1].usage is None
    assert result.usage.total_tokens == 0
    assert result.usage_unknown_calls == 2


def test_rate_limiter_waits_for_request_and_token_windows():
    clock = Clock()
    limiter = RateLimiter(
        requests_per_minute=2, tokens_per_minute=1000, clock=clock.time, sleep=clock.sleep
    )
    assert limiter.acquire(100) == 0
    clock.now = 10
    assert limiter.acquire(100) == 0
    assert limiter.acquire(100) == pytest.approx(50)
    clock.now = 200
    limiter.acquire(900)
    limiter.settle(100)
    assert limiter.acquire(800) == 0
    assert limiter.acquire(5000) == pytest.approx(60)


def test_settings_from_env_file_hide_the_key(tmp_path, monkeypatch):
    for name in ("LLM_API_KEY", "LLM_MODEL", "LLM_RPM_LIMIT"):
        monkeypatch.delenv(name, raising=False)
    env = tmp_path / ".env"
    env.write_text(f"LLM_API_KEY={SECRET}\nLLM_RPM_LIMIT=20\nLLM_TPM_LIMIT=100000\n")
    loaded = load_settings(env)
    assert loaded.api_key.get_secret_value() == SECRET
    assert SECRET not in repr(loaded)
    assert (loaded.safe_rpm, loaded.safe_tpm) == (16, 80000)
    with pytest.raises(ValueError):
        load_settings(tmp_path / "missing.env")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        LLMClient.from_settings(LLMSettings.model_validate({}))


def test_retry_after_formats():
    now = datetime(2026, 1, 1, tzinfo=UTC)
    assert parse_retry_after("3.5") == 3.5
    assert parse_retry_after("Thu, 01 Jan 2026 00:00:10 GMT", now=now) == 10
    assert parse_retry_after("soon") is None
    assert parse_retry_after(None) is None
    assert parse_retry_after("100000") == 300


def test_prompt_contains_only_question_and_context():
    messages = build_messages("Who won?", "[d:1 | p:1:0]\nText")
    text = json.dumps(messages)
    assert "Who won?" in text
    assert "d:1" in text
    assert "question_type" not in text
    assert "Insufficient information" in messages[0]["content"]


def test_parse_answer_and_match():
    parsed = parse_answer("Answer: Sam Bankman-Fried\nSources: d:3, d:7, d:3")
    assert parsed.answer == "Sam Bankman-Fried"
    assert parsed.cited_doc_ids == ["d:3", "d:7"]
    assert not parsed.abstain
    assert parse_answer("Answer: Insufficient information.").abstain
    assert parse_answer("**Answer:** Yes").answer == "Yes"
    assert parse_answer("Answer: No\n**Sources:** d:4").cited_doc_ids == ["d:4"]
    assert parse_answer("Yes\nSources: none").answer == "Yes"
    assert answer_match("Yes.", "Yes") == (True, True)
    assert answer_match("The answer is yes", "Yes") == (False, True)
    assert answer_match("yesterday", "Yes") == (False, False)


def test_cache_key_depends_on_config_and_prompt():
    params = GenerationParams(model="m", base_url="u")
    messages = build_messages("q", "c")
    assert cache_key(params, messages, "a") == cache_key(params, messages, "a")
    assert cache_key(params, messages, "a") != cache_key(params, messages, "b")
    other = GenerationParams(model="m", base_url="u", max_tokens=10)
    assert cache_key(params, messages, "a") != cache_key(other, messages, "a")


@pytest.fixture
def generation_inputs(tmp_path):
    rows = [
        search_result("q:1", ["d:1"], ["d:1"]),
        search_result("q:2", ["d:2"], abstain=True),
        search_result("q:3", ["d:3"], ["d:3"]),
    ]
    results = tmp_path / "v-1" / "test.jsonl"
    results.parent.mkdir()
    results.write_text("".join(json.dumps(r) + "\n" for r in rows))
    queries = tmp_path / "queries.test.jsonl"
    queries.write_text(
        "".join(json.dumps({"query_id": r["query_id"], "query": r["query"]}) + "\n" for r in rows)
    )
    sample = tmp_path / "generation_sample.json"
    sample.write_text(json.dumps({"query_ids": ["q:1", "q:2", "q:3"]}))
    return results, queries, sample, tmp_path / "out" / "generation.jsonl"


def test_generation_resume_abstain_and_errors(generation_inputs):
    results, queries, sample, output = generation_inputs
    clock = Clock()
    error = status_error(openai.BadRequestError, 400)
    create = FakeCreate(completion(), error)
    made = []

    def factory():
        made.append(1)
        return client_with(create, clock)

    config = settings()
    summary = run_generation(results, queries, sample, output, config, client_factory=factory)
    assert summary["api_requests"] == 2
    assert summary["errors"] == 1
    records = {r.query_id: r for r in load_generation_log(output)}
    assert records["q:2"].llm_calls == 0
    assert records["q:2"].llm_total_tokens == 0
    assert records["q:2"].answer == ABSTAIN_TEXT
    assert records["q:2"].abstain_reason == "retrieval"
    assert records["q:1"].llm_total_tokens == 105
    assert records["q:1"].usage_complete
    assert records["q:1"].cited_doc_ids == ["d:1", "d:2"]
    assert records["q:3"].error is not None
    assert not records["q:3"].usage_complete
    assert output.with_suffix(".manifest.json").exists()

    create.outcomes.append(completion("Answer: No", usage=(90, 3, 93)))
    again = run_generation(results, queries, sample, output, config, client_factory=factory)
    assert mapping(again["plan"])["reused"] == 2
    assert again["api_requests"] == 1
    assert len(load_generation_log(output)) == 4
    assert len(made) == 2

    third = run_generation(results, queries, sample, output, config, client_factory=factory)
    assert mapping(third["plan"])["api_requests_needed"] == 0
    assert third["written"] == 0
    assert len(made) == 2


def test_generation_dry_run_and_query_mismatch(generation_inputs):
    results, queries, sample, output = generation_inputs
    plan = mapping(
        run_generation(results, queries, sample, output, settings(), dry_run=True)["plan"]
    )
    assert plan["api_requests_needed"] == 2
    assert plan["early_abstain_without_api"] == 1
    assert not output.exists()
    queries.write_text(json.dumps({"query_id": "q:1", "query": "changed"}) + "\n")
    with pytest.raises(ValueError):
        run_generation(results, queries, sample, output, settings(), dry_run=True)
