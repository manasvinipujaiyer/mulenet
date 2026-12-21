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


def valid_references(pack: dict) -> str:
    """Every field path of this pack: one line each, and the context rows by their index range."""
    alert = [k for k in pack["alert"] if k != "features"]
    lines = ["Valid field paths in this pack. Cite only these, exactly as written."]
    lines += [f"field:alert.{name}" for name in alert]
    lines += [f"field:alert.features.{name}" for name in pack["alert"]["features"]]
    for i, account in enumerate(pack["accounts"]):
        base = f"field:accounts[{i}]"
        lines += [f"{base}.account_key", f"{base}.role_in_alert"]
        lines += [f"{base}.window.{name}" for name in account["window"]]
        lines += [f"{base}.left_out.{name}" for name in account["left_out"]]
        for name, value in account["counts"].items():
            if name == "self_transfers":
                lines.append(f"{base}.counts.self_transfers.count")
                lines += [
                    f"{base}.counts.self_transfers.total_by_currency.{currency}"
                    for currency in value["total_by_currency"]
                ]
            elif isinstance(value, dict):
                lines += [f"{base}.counts.{name}.{currency}" for currency in value]
            else:
                lines.append(f"{base}.counts.{name}")
    row_fields = None
    for i, account in enumerate(pack["accounts"]):
        for side, rows in account["context"].items():
            name = f"accounts[{i}].context.{side}"
            if not rows:
                lines.append(f"{name} has no rows: cite nothing in it.")
                continue
            row_fields = row_fields or list(rows[0])
            numbers = ", ".join(f"[{n}] is tx {row['tx_index']}" for n, row in enumerate(rows))
            lines.append(f"Rows of field:{name}: {numbers}.")
    if row_fields:
        lines.append(
            "A field of a row is written like field:accounts[0].context.before[0].amount_paid. "
            "The row fields are: " + ", ".join(row_fields) + "."
        )
    return "\n".join(lines)


def build_messages_v3(pack: dict) -> list[dict]:
    system, closing = split_prompt(prompt_path("v3"))
    content = PACK_LABEL + pack_text(pack) + "\n\n" + valid_references(pack) + "\n\n" + closing
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]


def messages_for(pack: dict, version: str) -> list[dict]:
    return (
        build_messages_v3(pack) if version == "v3" else build_messages(pack, prompt_path(version))
    )


def build_messages(pack: dict, path: str | Path = PROMPT_PATH) -> list[dict]:
    system, closing = split_prompt(path)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": PACK_LABEL + pack_text(pack) + "\n\n" + closing},
    ]
