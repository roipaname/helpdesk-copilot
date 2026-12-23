import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"

DIRECTORIES: list[Path] = [DATA_DIR]

for directory in DIRECTORIES:
    directory.mkdir(parents=True, exist_ok=True)


ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL = os.getenv(
    "CLAUDE_MODEL", "claude-haiku-5-5"
)  # cheap default while learning
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "1024"))
