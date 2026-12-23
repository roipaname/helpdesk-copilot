"""One real API call through the raw client."""

from src.config import CLAUDE_MODEL
from src.raw_client import create_message

r = create_message(
    [{"role": "user", "content": "In one sentence, what does an ISP do?"}],
    model=CLAUDE_MODEL,
    max_tokens=100,
)
print(r.text)
print(
    f"[{r.input_tokens} in / {r.output_tokens} out tokens | stop: {r.stop_reason} | {r.request_id}]"
)
