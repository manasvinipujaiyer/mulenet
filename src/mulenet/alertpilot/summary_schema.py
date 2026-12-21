"""The fixed format of a drafted summary, and the checks that decide a "format failure".

The model must return JSON only, with exactly three keys:

- ``pattern``: one of the eight pattern names, or ``"no clear pattern"``;
- ``claims``: a non-empty list, each claim a ``type``, a ``value`` and ``cites`` (at least one);
- ``summary``: text of 3-6 sentences built from the claims, each sentence citing ``[tx:<n>]`` or
  ``[field:<path>]``.

A cite is the string ``tx:<tx_index>`` or ``field:<path>``, with the path written as in the pack:
``alert.score``, ``accounts[0].counts.distinct_counterparties_in``,
``accounts[1].context.before[2].amount_paid``. A path segment may hold spaces, because the pack
keys its currency totals by name: ``accounts[1].counts.total_out_by_currency.Mexican Peso``.

A **format failure** is output that is not valid JSON or does not match the schema. The sentence
rules (3-6 sentences, each cited) are checked too, but only reported: they are not part of the
schema and are not format failures. Nothing here reads a label, a pattern file or the answer key.
"""

import json
import re

from mulenet.alertpilot.schema import closed, errors

PATTERN_NAMES = (
    "BIPARTITE",
    "CYCLE",
    "FAN-IN",
    "FAN-OUT",
    "GATHER-SCATTER",
    "RANDOM",
    "SCATTER-GATHER",
    "STACK",
)
NO_PATTERN = "no clear pattern"
CLAIM_TYPES = ("amount", "time", "account", "count", "flow", "pattern")
SEGMENT = r"[A-Za-z_][\w ]*(?:\[\d+\])?"  # spaces allowed: currency names such as "US Dollar"
FIELD_PATH = rf"{SEGMENT}(?:\.{SEGMENT})*"
CITE = rf"tx:\d+|field:{FIELD_PATH}"
MIN_SENTENCES, MAX_SENTENCES = 3, 6

CLAIM = closed(
    {
        "type": {"type": "string", "enum": list(CLAIM_TYPES)},
        "value": {"type": ["string", "number"]},
        "cites": {
            "type": "array",
            "items": {"type": "string", "pattern": CITE},
            "minItems": 1,
        },
    }
)
SUMMARY_SCHEMA = closed(
    {
        "pattern": {"type": "string", "enum": [*PATTERN_NAMES, NO_PATTERN]},
        "claims": {"type": "array", "items": CLAIM, "minItems": 1},
        "summary": {"type": "string", "minLength": 1},
    }
)
MAX_CLAIMS_V2 = 8
SUMMARY_SCHEMA_V2 = closed(
    {
        **SUMMARY_SCHEMA["properties"],
        "claims": {**SUMMARY_SCHEMA["properties"]["claims"], "maxItems": MAX_CLAIMS_V2},
    }
)


STRING = {"type": "string"}
CITES = CLAIM["properties"]["cites"]


def claim_branch(kinds: list[str], **fields: dict) -> dict:
    return closed({"type": {"type": "string", "enum": kinds}, **fields, "cites": CITES})


CLAIM_V3 = {
    "anyOf": [
        claim_branch(
            ["flow"],
            from_account=STRING,
            to_account=STRING,
            amount={"type": "number"},
            currency=STRING,
            tx_index={"type": "integer"},
        ),
        claim_branch(["count"], value={"type": "integer"}),
        claim_branch(
            ["amount", "time", "account", "pattern"], value={"type": ["string", "number"]}
        ),
    ]
}
SUMMARY_SCHEMA_V3 = closed(
    {
        **SUMMARY_SCHEMA["properties"],
        "claims": {"type": "array", "items": CLAIM_V3, "minItems": 1, "maxItems": MAX_CLAIMS_V2},
    }
)


def server_schema(schema):
    """The schema as sent to Ollama: without the regex ``pattern`` rules, which are still checked
    here on the reply. A property that is *named* ``pattern`` is kept."""
    if isinstance(schema, dict):
        return {
            key: server_schema(value)
            for key, value in schema.items()
            if not (key == "pattern" and isinstance(value, str))
        }
    if isinstance(schema, list):
        return [server_schema(item) for item in schema]
    return schema


INLINE_CITE = re.compile(rf"\[(?:{CITE})\]")


def parse_output(text: str, schema: dict = SUMMARY_SCHEMA) -> tuple[dict | None, dict | None]:
    """The parsed summary and ``None``, or ``None`` and the format failure.

    A failure is ``{"kind": "invalid_json" | "schema", "detail": ...}``. Nothing is repaired:
    fenced or padded JSON is a failure.
    """
    try:
        data = json.loads(text)
    except ValueError as error:
        return None, {"kind": "invalid_json", "detail": str(error)[:200]}
    problems = errors(data, schema)
    if problems:
        return None, {"kind": "schema", "detail": "; ".join(problems[:5])}
    return data, None


def sentences(summary: str) -> list[str]:
    """Sentences split after ., ! or ?. A piece with no letters joins the one before it."""
    pieces = [p for p in re.split(r"(?<=[.!?])\s+", summary.strip()) if p]
    merged: list[str] = []
    for piece in pieces:
        if merged and not re.search(r"[A-Za-z]", INLINE_CITE.sub("", piece)):
            merged[-1] += " " + piece
        else:
            merged.append(piece)
    return merged


def summary_rule_problems(summary: str) -> list[str]:
    """The sentence rules a summary breaks. Reported, never a format failure."""
    parts = sentences(summary)
    problems = []
    if not MIN_SENTENCES <= len(parts) <= MAX_SENTENCES:
        problems.append(f"{len(parts)} sentences, not {MIN_SENTENCES}-{MAX_SENTENCES}")
    uncited = sum(1 for part in parts if not INLINE_CITE.search(part))
    if uncited:
        problems.append(f"{uncited} sentences without a citation")
    return problems
