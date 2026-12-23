"""Milestone 1 acceptance tests: a raw HTTP client for the Messages API.

No real API calls: httpx.MockTransport plays the part of the API, so these tests
check exactly what your code SENDS and how it handles what comes BACK.

Run:  uv run pytest tests/test_m1_raw_client.py -v
"""

import json

import httpx
import pytest
from src.raw_client import API_VERSION, APIError, RawResponse, create_message

MODEL = "claude-haiku-5-5"
USER_MSG = [{"role": "user", "content": "Hello"}]


def ok_body(text="Hi there!", stop_reason="end_turn", content=None):
    return {
        "id": "msg_01",
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": content if content is not None else [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 12, "output_tokens": 5},
    }


def error_body(status_type, message):
    return {"type": "error", "error": {"type": status_type, "message": message}}


class FakeAPI:
    """Returns the queued responses in order and records every request."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.responses.pop(0)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self))

    def body(self, i=0) -> dict:
        return json.loads(self.requests[i].content)


def respond(status=200, body=None, headers=None):
    return httpx.Response(
        status,
        json=body if body is not None else ok_body(),
        headers={"request-id": "req_test_123", **(headers or {})},
    )


# ---------- 1. what you send ----------


def test_posts_to_the_messages_endpoint():
    api = FakeAPI(respond())
    create_message(
        USER_MSG, model=MODEL, max_tokens=100, api_key="sk-test", client=api.client()
    )
    req = api.requests[0]
    assert req.method == "POST"
    assert str(req.url) == "https://api.anthropic.com/v1/messages"


def test_sends_the_required_headers():
    api = FakeAPI(respond())
    create_message(
        USER_MSG, model=MODEL, max_tokens=100, api_key="sk-test", client=api.client()
    )
    h = api.requests[0].headers
    assert h["authorization"] == "Bearer sk-test"
    assert h["anthropic-version"] == API_VERSION == "2026-10-21"
    assert h["content-type"].startswith("application/json")


def test_body_contains_model_max_tokens_and_messages():
    api = FakeAPI(respond())
    create_message(
        USER_MSG, model=MODEL, max_tokens=100, api_key="sk-test", client=api.client()
    )
    body = api.body()
    assert body["model"] == MODEL
    assert body["max_tokens"] == 100
    assert body["messages"] == USER_MSG


def test_system_prompt_is_sent_only_when_given():
    api = FakeAPI(respond(), respond())
    create_message(
        USER_MSG, model=MODEL, max_tokens=50, api_key="k", client=api.client()
    )
    create_message(
        USER_MSG,
        model=MODEL,
        max_tokens=50,
        system="Be brief.",
        api_key="k",
        client=api.client(),
    )
    assert "system" not in api.body(0)
    assert api.body(1)["system"] == "Be brief."


def test_never_sends_removed_sampling_parameters():
    # In API version 2026-10-21, temperature / top_p / top_k cause a 400 on every model.
    api = FakeAPI(respond())
    create_message(
        USER_MSG, model=MODEL, max_tokens=50, api_key="k", client=api.client()
    )
    assert not {"temperature", "top_p", "top_k"} & set(api.body())


def test_reads_api_key_from_environment(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-from-env")
    api = FakeAPI(respond())
    create_message(USER_MSG, model=MODEL, max_tokens=50, client=api.client())
    assert api.requests[0].headers["authorization"] == "Bearer sk-from-env"


def test_missing_api_key_fails_before_any_request(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    api = FakeAPI()
    with pytest.raises(ValueError):
        create_message(USER_MSG, model=MODEL, max_tokens=50, client=api.client())
    assert api.requests == []


# ---------- 2. what you get back ----------


def test_parses_a_successful_response():
    api = FakeAPI(respond())
    r = create_message(
        USER_MSG, model=MODEL, max_tokens=50, api_key="k", client=api.client()
    )
    assert isinstance(r, RawResponse)
    assert r.text == "Hi there!"
    assert r.stop_reason == "end_turn"
    assert (r.input_tokens, r.output_tokens) == (12, 5)
    assert r.model == MODEL
    assert r.request_id == "req_test_123"  # from the response HEADER, not the body


def test_joins_multiple_text_blocks_and_skips_other_block_types():
    content = [
        {"type": "text", "text": "Part one. "},
        {"type": "thinking", "thinking": "internal", "signature": "sig"},
        {"type": "text", "text": "Part two."},
    ]
    api = FakeAPI(respond(body=ok_body(content=content)))
    r = create_message(
        USER_MSG, model=MODEL, max_tokens=50, api_key="k", client=api.client()
    )
    assert r.text == "Part one. Part two."


def test_reports_max_tokens_stop_reason():
    api = FakeAPI(respond(body=ok_body(text="cut off mid", stop_reason="max_tokens")))
    r = create_message(
        USER_MSG, model=MODEL, max_tokens=3, api_key="k", client=api.client()
    )
    assert r.stop_reason == "max_tokens"


# ---------- 3. errors ----------


def test_client_error_raises_api_error_with_details():
    api = FakeAPI(
        respond(400, error_body("invalid_request_error", "max_tokens: field required"))
    )
    with pytest.raises(APIError) as exc:
        create_message(
            USER_MSG,
            model=MODEL,
            max_tokens=50,
            api_key="k",
            client=api.client(),
            sleep=lambda s: None,
        )
    e = exc.value
    assert e.status_code == 400
    assert e.error_type == "invalid_request_error"
    assert "max_tokens" in e.message
    assert e.request_id == "req_test_123"


@pytest.mark.parametrize("status", [400, 401, 403, 404, 413])
def test_non_retryable_errors_are_not_retried(status):
    api = FakeAPI(respond(status, error_body("some_error", "nope")))
    with pytest.raises(APIError):
        create_message(
            USER_MSG,
            model=MODEL,
            max_tokens=50,
            api_key="k",
            client=api.client(),
            sleep=lambda s: None,
        )
    assert len(api.requests) == 1


@pytest.mark.parametrize(
    "status, etype",
    [(429, "rate_limit_error"), (529, "overloaded_error"), (500, "api_error")],
)
def test_retryable_errors_are_retried_then_succeed(status, etype):
    api = FakeAPI(respond(status, error_body(etype, "try again")), respond())
    r = create_message(
        USER_MSG,
        model=MODEL,
        max_tokens=50,
        api_key="k",
        client=api.client(),
        sleep=lambda s: None,
    )
    assert r.text == "Hi there!"
    assert len(api.requests) == 2


def test_gives_up_after_max_retries():
    api = FakeAPI(
        *[respond(529, error_body("overloaded_error", "busy")) for _ in range(3)]
    )
    with pytest.raises(APIError) as exc:
        create_message(
            USER_MSG,
            model=MODEL,
            max_tokens=50,
            api_key="k",
            client=api.client(),
            max_retries=2,
            sleep=lambda s: None,
        )
    assert exc.value.status_code == 529
    assert len(api.requests) == 3  # 1 attempt + 2 retries


def test_backoff_is_exponential():
    waits = []
    api = FakeAPI(
        *[respond(529, error_body("overloaded_error", "busy")) for _ in range(3)],
        respond(),
    )
    create_message(
        USER_MSG,
        model=MODEL,
        max_tokens=50,
        api_key="k",
        client=api.client(),
        max_retries=3,
        sleep=waits.append,
    )
    assert len(waits) == 3
    assert waits[0] < waits[1] < waits[2]  # e.g. 1, 2, 4 seconds


def test_honours_retry_after_header():
    waits = []
    api = FakeAPI(
        respond(
            429,
            error_body("rate_limit_error", "slow down"),
            headers={"retry-after": "7"},
        ),
        respond(),
    )
    create_message(
        USER_MSG,
        model=MODEL,
        max_tokens=50,
        api_key="k",
        client=api.client(),
        sleep=waits.append,
    )
    assert waits == [7.0]


def test_error_body_that_is_not_json_still_raises_api_error():
    api = FakeAPI(
        httpx.Response(502, text="<html>Bad Gateway</html>"),
        httpx.Response(502, text="<html>Bad Gateway</html>"),
        httpx.Response(502, text="<html>Bad Gateway</html>"),
    )
    with pytest.raises(APIError) as exc:
        create_message(
            USER_MSG,
            model=MODEL,
            max_tokens=50,
            api_key="k",
            client=api.client(),
            sleep=lambda s: None,
        )
    assert exc.value.status_code == 502
