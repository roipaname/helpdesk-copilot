"""Milestone 2 tests: conversation memory, the token budget, streaming and cost.

Streaming is tested against a fake server that sends real server-sent events (SSE),
exactly the format the API streams, so the SDK parses it the same way it would live.
"""

import io
import json

import anthropic
import pytest

# Recent Anthropic SDKs are built on httpx2, the successor to httpx; older ones use httpx.
# Mocks for the SDK must come from the same package the SDK uses.
try:
    import httpx2 as sdk_httpx
except ImportError:
    import httpx as sdk_httpx

from src.chat import Conversation, Usage, api_counter, stream_reply

MODEL = "claude-haiku-5-5"


def char_counter(messages, system):
    """Fake token counter: 1 'token' per character. Deterministic and free."""
    return len(system) + sum(len(m["content"]) for m in messages)


def make_conv(budget=1000, system="sys"):
    return Conversation(system, budget, char_counter)


# ---------- memory and the token budget ----------


def test_history_alternates_user_and_assistant():
    conv = make_conv()
    conv.add_user("hi")
    conv.add_assistant("hello")
    conv.add_user("help")
    assert [m["role"] for m in conv.messages] == ["user", "assistant", "user"]


def test_no_trimming_under_budget():
    conv = make_conv(budget=1000)
    conv.add_user("short question")
    assert conv.trim() == 0
    assert len(conv.messages) == 1


def test_trims_oldest_pairs_first_and_keeps_the_latest_message():
    conv = make_conv(budget=40, system="")
    for i in range(5):
        conv.add_user(f"question {i}")  # 10 chars
        conv.add_assistant(f"answer {i}")  # 8 chars
    conv.add_user("latest question")  # 15 chars
    dropped = conv.trim()
    assert dropped % 2 == 0 and dropped > 0
    assert conv.messages[-1]["content"] == "latest question"
    assert conv.messages[0]["role"] == "user"  # API rule: start with user
    assert char_counter(conv.messages, "") <= 40
    # the oldest turns went first
    assert all("question 0" != m["content"] for m in conv.messages)


def test_message_alone_over_budget_raises():
    conv = make_conv(budget=10, system="")
    conv.add_user("this message is far too long for the budget")
    with pytest.raises(ValueError):
        conv.trim()


def test_undo_last_user_keeps_history_valid():
    conv = make_conv()
    conv.add_user("a")
    conv.add_assistant("b")
    conv.add_user("c")
    conv.undo_last_user()
    assert [m["role"] for m in conv.messages] == ["user", "assistant"]


# ---------- cost ----------


def test_cost_calculation():
    u = Usage()
    u.add(type("U", (), {"input_tokens": 1_000_000, "output_tokens": 200_000})())
    assert u.cost_usd(MODEL) == pytest.approx(0.10 + 0.10)  # $0.10/M in + $0.50/M out


# ---------- streaming against a fake SSE server ----------


def sse(*events) -> bytes:
    return "".join(
        f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events
    ).encode()


def streamed_reply(chunks, stop_reason="end_turn"):
    events = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": MODEL,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 42, "output_tokens": 1},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
    ]
    events += [
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": c},
        }
        for c in chunks
    ]
    events += [
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": 9},
        },
        {"type": "message_stop"},
    ]
    return sse(*events)


def fake_client(handler) -> anthropic.Anthropic:
    return anthropic.Anthropic(
        api_key="test",
        http_client=sdk_httpx.Client(transport=sdk_httpx.MockTransport(handler)),
    )


def test_stream_reply_prints_chunks_and_records_the_reply():
    sent = {}

    def handler(request):
        sent.update(json.loads(request.content))
        return sdk_httpx.Response(
            200,
            content=streamed_reply(["Try ", "restarting ", "your router."]),
            headers={"content-type": "text/event-stream"},
        )

    conv = make_conv(system="You are Nimbus Helpdesk.")
    conv.add_user("My internet is down")
    out = io.StringIO()
    final = stream_reply(
        fake_client(handler), conv, model=MODEL, max_tokens=200, out=out
    )

    assert out.getvalue() == "Try restarting your router.\n"  # streamed piece by piece
    assert conv.messages[-1] == {
        "role": "assistant",
        "content": "Try restarting your router.",
    }
    assert final.usage.input_tokens == 42 and final.usage.output_tokens == 9
    assert sent["stream"] is True
    assert sent["system"] == "You are Nimbus Helpdesk."
    assert sent["messages"] == [{"role": "user", "content": "My internet is down"}]


def test_stream_reply_reports_max_tokens():
    def handler(request):
        return sdk_httpx.Response(
            200,
            content=streamed_reply(["Cut"], stop_reason="max_tokens"),
            headers={"content-type": "text/event-stream"},
        )

    conv = make_conv()
    conv.add_user("Explain everything")
    final = stream_reply(
        fake_client(handler), conv, model=MODEL, max_tokens=1, out=io.StringIO()
    )
    assert final.stop_reason == "max_tokens"


def test_api_counter_uses_the_count_tokens_endpoint():
    seen = {}

    def handler(request):
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return sdk_httpx.Response(200, json={"input_tokens": 57})

    count = api_counter(fake_client(handler), MODEL)
    assert count([{"role": "user", "content": "hi"}], "sys") == 57
    assert seen["path"] == "/v1/messages/count_tokens"
    assert seen["body"]["system"] == "sys" and seen["body"]["model"] == MODEL
