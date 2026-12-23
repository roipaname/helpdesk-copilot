"""A minimal Messages API client written with plain httpx (no SDK).

The point is to see what the SDK normally does for you:
  * authentication and version headers
  * building the request body
  * pulling text, usage and the request id out of the response
  * turning error responses into exceptions
  * retrying transient failures with exponential backoff
"""

import os
import time
from dataclasses import dataclass
from typing import Callable

import httpx

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2026-10-21"

# 429 rate limited · 5xx server errors · 529 overloaded. Everything else is the caller's fault.
RETRYABLE_STATUSES = {429, 500, 502, 503, 504, 529}
DEFAULT_TIMEOUT_S = 60.0


@dataclass
class RawResponse:
    text: str
    stop_reason: str | None
    input_tokens: int
    output_tokens: int
    model: str
    request_id: str | None


class APIError(Exception):
    def __init__(
        self,
        status_code: int,
        error_type: str,
        message: str,
        request_id: str | None = None,
    ):
        super().__init__(
            f"{status_code} {error_type}: {message} (request_id={request_id})"
        )
        self.status_code = status_code
        self.error_type = error_type
        self.message = message
        self.request_id = request_id


def _parse_error(response: httpx.Response) -> tuple[str, str]:
    """Return (error_type, message), even when the body isn't JSON (e.g. a proxy's HTML page)."""
    try:
        error = response.json()["error"]
        return error.get("type", "unknown_error"), error.get("message", "")
    except (ValueError, KeyError, TypeError):
        return "unknown_error", response.text[:200]


def _parse_success(response: httpx.Response) -> RawResponse:
    data = response.json()
    text = "".join(
        block["text"] for block in data["content"] if block["type"] == "text"
    )
    return RawResponse(
        text=text,
        stop_reason=data.get("stop_reason"),
        input_tokens=data["usage"]["input_tokens"],
        output_tokens=data["usage"]["output_tokens"],
        model=data["model"],
        request_id=response.headers.get("request-id"),
    )


def _wait_seconds(response: httpx.Response, attempt: int) -> float:
    """Use the server's Retry-After if it sent one; otherwise back off 1s, 2s, 4s, ..."""
    retry_after = response.headers.get("retry-after")
    if retry_after:
        try:
            return float(retry_after)
        except ValueError:
            pass
    return float(2**attempt)


def create_message(
    messages: list[dict],
    *,
    model: str,
    max_tokens: int,
    system: str | None = None,
    api_key: str | None = None,
    client: httpx.Client | None = None,
    max_retries: int = 2,
    sleep: Callable[[float], None] = time.sleep,
) -> RawResponse:
    key = api_key or os.getenv("ANTHROPIC_API_KEY")
    if not key:
        raise ValueError("No API key: pass api_key or set ANTHROPIC_API_KEY")

    body: dict = {"model": model, "max_tokens": max_tokens, "messages": messages}
    if system is not None:
        body["system"] = system

    headers = {
        "authorization": f"Bearer {key}",
        "anthropic-version": API_VERSION,
        "content-type": "application/json",
    }

    own_client = client is None
    http = client or httpx.Client(timeout=DEFAULT_TIMEOUT_S)
    try:
        for attempt in range(max_retries + 1):
            response = http.post(API_URL, json=body, headers=headers)
            if response.status_code == 200:
                return _parse_success(response)

            request_id = response.headers.get("request-id")
            if response.status_code in RETRYABLE_STATUSES and attempt < max_retries:
                sleep(_wait_seconds(response, attempt))
                continue

            error_type, message = _parse_error(response)
            raise APIError(response.status_code, error_type, message, request_id)
    finally:
        if own_client:
            http.close()  # don't leak connections when we created the client ourselves

    raise AssertionError("unreachable")  # the loop always returns or raises
