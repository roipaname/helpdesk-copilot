"""Milestone 2: a streaming chat CLI with memory, token counting and a history budget.

    uv run python -m src.chat

Commands: /reset  /history  /system <text>  /cost  /quit

What it shows:
  * streaming: text appears as Claude writes it, instead of after the whole reply
  * memory: the API is stateless, so WE send the whole conversation every turn
  * token counting: the count_tokens endpoint measures a request before you send it
  * a budget: when history gets too long, the oldest turns are dropped
"""

import sys
from dataclasses import dataclass
from typing import Callable, TextIO

import anthropic

from src.config import CLAUDE_MODEL, MAX_HISTORY_TOKENS, MAX_OUTPUT_TOKENS, PRICES

DEFAULT_SYSTEM = (
    "You are Nimbus Helpdesk, the support assistant for Nimbus, an internet provider. "
    "Be friendly, brief and practical."
)

TokenCounter = Callable[[list[dict], str], int]


# ---------- conversation memory ----------


class Conversation:
    """The message history we resend every turn, kept under a token budget."""

    def __init__(self, system: str, max_tokens: int, counter: TokenCounter):
        self.system = system
        self.max_tokens = max_tokens
        self.counter = counter
        self.messages: list[dict] = []

    def add_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def add_assistant(self, text: str) -> None:
        self.messages.append({"role": "assistant", "content": text})

    def undo_last_user(self) -> None:
        if self.messages and self.messages[-1]["role"] == "user":
            self.messages.pop()

    def tokens(self) -> int:
        return self.counter(self.messages, self.system) if self.messages else 0

    def trim(self) -> int:
        """Drop the oldest user+assistant pair until we fit the budget. Returns messages dropped.

        Rules the API imposes: the history must start with a user message and alternate.
        Dropping whole pairs from the front keeps both true. The latest user message is
        never dropped; if it alone is over budget, that's an error the caller must handle.
        """
        assert self.messages and self.messages[-1]["role"] == "user", (
            "trim() before sending a user turn"
        )
        dropped = 0
        while (
            len(self.messages) > 1
            and self.counter(self.messages, self.system) > self.max_tokens
        ):
            del self.messages[:2]
            dropped += 2
        if self.counter(self.messages, self.system) > self.max_tokens:
            raise ValueError("Your message alone is longer than the history budget")
        return dropped


# ---------- cost ----------


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, usage) -> None:
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens

    def cost_usd(self, model: str) -> float:
        p = PRICES.get(model, {"input": 0.0, "output": 0.0})
        return (
            self.input_tokens * p["input"] + self.output_tokens * p["output"]
        ) / 1_000_000


# ---------- streaming ----------


def api_counter(client: anthropic.Anthropic, model: str) -> TokenCounter:
    """Count tokens with the API's count_tokens endpoint (free, but it is a network call)."""

    def count(messages: list[dict], system: str) -> int:
        return client.messages.count_tokens(
            model=model, system=system, messages=messages
        ).input_tokens

    return count


def stream_reply(
    client: anthropic.Anthropic,
    conv: Conversation,
    model: str = CLAUDE_MODEL,
    max_tokens: int = MAX_OUTPUT_TOKENS,
    out: TextIO = sys.stdout,
):
    """Stream Claude's reply to `out`, add it to the conversation, return the final Message."""
    with client.messages.stream(
        model=model, max_tokens=max_tokens, system=conv.system, messages=conv.messages
    ) as stream:
        for text in stream.text_stream:
            out.write(text)
            out.flush()
        final = stream.get_final_message()
    out.write("\n")
    reply = "".join(b.text for b in final.content if b.type == "text")
    conv.add_assistant(reply)
    return final


# ---------- CLI ----------


def main() -> None:
    client = anthropic.Anthropic()
    conv = Conversation(
        DEFAULT_SYSTEM, MAX_HISTORY_TOKENS, api_counter(client, CLAUDE_MODEL)
    )
    session = Usage()
    print(
        f"Nimbus Helpdesk ({CLAUDE_MODEL}). Commands: /reset /history /system <text> /cost /quit"
    )

    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue

        # --- commands ---
        if text == "/quit":
            break
        if text == "/reset":
            conv.messages.clear()
            print("(history cleared)")
            continue
        if text == "/history":
            print(
                f"({len(conv.messages)} messages, {conv.tokens()} tokens of {conv.max_tokens} budget)"
            )
            continue
        if text.startswith("/system "):
            conv.system = text.removeprefix("/system ").strip()
            print("(system prompt updated)")
            continue
        if text == "/cost":
            print(
                f"(session: {session.input_tokens} in / {session.output_tokens} out tokens, "
                f"${session.cost_usd(CLAUDE_MODEL):.5f})"
            )
            continue

        # --- a chat turn ---
        conv.add_user(text)
        try:
            dropped = conv.trim()
            if dropped:
                print(
                    f"(dropped {dropped} old messages to stay under {conv.max_tokens} tokens)"
                )
            print("nimbus> ", end="", flush=True)
            final = stream_reply(client, conv)
        except KeyboardInterrupt:
            conv.undo_last_user()  # keep history valid: no user turn without a reply
            print("\n(interrupted; that turn was discarded)")
            continue
        except ValueError as e:
            conv.undo_last_user()
            print(f"({e})")
            continue
        except anthropic.APIStatusError as e:
            conv.undo_last_user()
            print(
                f"\n(API error {e.status_code}: {e.message}; request id {e.request_id})"
            )
            continue
        except anthropic.APIConnectionError:
            conv.undo_last_user()
            print("\n(network error; check your connection and try again)")
            continue

        session.add(final.usage)
        note = (
            " | reply cut off at max_tokens"
            if final.stop_reason == "max_tokens"
            else ""
        )
        print(
            f"[{final.usage.input_tokens} in / {final.usage.output_tokens} out | "
            f"history {len(conv.messages)} msgs | session ${session.cost_usd(CLAUDE_MODEL):.5f}{note}]"
        )


if __name__ == "__main__":
    main()
