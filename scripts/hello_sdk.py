"""The same call with the official SDK.

What the SDK handled that raw_client.py had to do by hand:
  1. Headers: authentication, anthropic-version and content-type are set automatically.
  2. Retries: 2 retries by default with exponential backoff on 429 / 5xx / 529 and
     connection errors, honouring Retry-After.
  3. Typed results and errors: content blocks are objects, and errors are typed exceptions
     (RateLimitError, APIStatusError, ...) carrying status_code and request_id.
Also: timeouts, connection pooling, streaming, pagination.
"""

import anthropic
from src.config import CLAUDE_MODEL

client = anthropic.Anthropic()
msg = client.messages.create(
    model=CLAUDE_MODEL,
    max_tokens=100,
    messages=[{"role": "user", "content": "In one sentence, what does an ISP do?"}],
)
print("".join(b.text for b in msg.content if b.type == "text"))
print(
    f"[{msg.usage.input_tokens} in / {msg.usage.output_tokens} out tokens | stop: {msg.stop_reason} | {msg._request_id}]"
)
