"""Build the model's messages from the fixed, versioned prompt file and one evidence pack.

The prompt text lives in ``prompts/summary_<version>.md``; ``PROMPT_VERSION`` is the default.
The part before the ``AFTER_MARKER`` line is
sent unchanged as the system message. The user message is the pack as compact JSON, followed by
the part after the marker: a closing instruction placed after the pack, because with the pack
last the model continued the pack instead of answering. Nothing here reads a label, a pattern
file or the answer key.
"""

import json
from pathlib import Path

PROMPT_VERSION = "v1"
PROMPTS_DIR = Path(__file__).parent / "prompts"
PROMPT_PATH = PROMPTS_DIR / f"summary_{PROMPT_VERSION}.md"
PACK_LABEL = "Evidence pack:\n"
AFTER_MARKER = "=== AFTER THE PACK ==="


def prompt_path(version: str) -> Path:
    return PROMPTS_DIR / f"summary_{version}.md"


def split_prompt(path: str | Path = PROMPT_PATH) -> tuple[str, str]:
    """The prompt text before the marker (system message) and after it (closing instruction)."""
    text = Path(path).read_text(encoding="utf-8")
    if text.count(AFTER_MARKER) != 1:
        raise ValueError(f"The prompt must contain the line {AFTER_MARKER!r} exactly once.")
    before, after = text.split(AFTER_MARKER)
    return before.strip(), after.strip()


def system_prompt(path: str | Path = PROMPT_PATH) -> str:
    return split_prompt(path)[0]


def pack_text(pack: dict) -> str:
    """The pack as compact JSON, exactly as the model sees it."""
    return json.dumps(pack, separators=(",", ":"), ensure_ascii=False)


def build_messages(pack: dict, path: str | Path = PROMPT_PATH) -> list[dict]:
    system, closing = split_prompt(path)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": PACK_LABEL + pack_text(pack) + "\n\n" + closing},
    ]
