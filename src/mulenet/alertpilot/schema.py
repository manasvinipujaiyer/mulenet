"""The fixed JSON schema of an evidence pack, and a small validator for it.

The schema is written as a JSON Schema subset (``type``, ``properties``, ``required``,
``additionalProperties``, ``items``, ``enum``, ``minItems``, ``maxItems``,
``minLength``, ``pattern``, ``anyOf``) so it can
be read as one. The validator implements only that subset, so MuleNet needs no extra dependency.
Every object is closed: a pack with a key the schema does not name fails, which is how a label or
a pattern would be caught.
"""

import re

from mulenet.model import KEPT_FEATURES

SCHEMA_VERSION = 1

NUMBER = {"type": "number"}
INTEGER = {"type": "integer"}
STRING = {"type": "string"}
BOOLEAN = {"type": "boolean"}
NUMBER_OR_NULL = {"type": ["number", "null"]}


def closed(properties: dict) -> dict:
    """An object with exactly these keys, all required."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def by_currency() -> dict:
    return {"type": "object", "additionalProperties": NUMBER}


TRANSACTION_FIELDS = {
    "tx_index": INTEGER,
    "timestamp": STRING,
    "sender_key": STRING,
    "receiver_key": STRING,
    "amount_paid": NUMBER,
    "payment_currency": STRING,
    "amount_received": NUMBER,
    "receiving_currency": STRING,
    "payment_format": STRING,
    "is_self_transfer": BOOLEAN,
}

CONTEXT_ROW = closed({**TRANSACTION_FIELDS, "minutes_from_alert": NUMBER, "account_role": STRING})

ACCOUNT = closed(
    {
        "account_key": STRING,
        "role_in_alert": STRING,
        "window": closed(
            {"start": STRING, "end": STRING, "cut_at_t2": BOOLEAN, "transactions": INTEGER}
        ),
        "context": closed(
            {
                "before": {"type": "array", "items": CONTEXT_ROW},
                "after": {"type": "array", "items": CONTEXT_ROW},
            }
        ),
        "left_out": closed({"before": INTEGER, "after": INTEGER}),
        "counts": closed(
            {
                "distinct_counterparties_in": INTEGER,
                "distinct_counterparties_out": INTEGER,
                "total_in_by_currency": by_currency(),
                "total_out_by_currency": by_currency(),
                "self_transfers": closed({"count": INTEGER, "total_by_currency": by_currency()}),
            }
        ),
    }
)

PACK_SCHEMA = closed(
    {
        "schema_version": INTEGER,
        "split": STRING,
        "rules": closed(
            {"window_hours": INTEGER, "cap_per_side": INTEGER, "t2": STRING, "model_sha256": STRING}
        ),
        "alert": closed(
            {
                **TRANSACTION_FIELDS,
                "day": STRING,
                "score": NUMBER,
                "rank": INTEGER,
                "features": closed({name: NUMBER_OR_NULL for name in KEPT_FEATURES}),
            }
        ),
        "accounts": {"type": "array", "items": ACCOUNT},
    }
)

_TYPES = {
    "object": dict,
    "array": list,
    "string": str,
    "boolean": bool,
    "null": type(None),
}


def type_matches(value, name: str) -> bool:
    if name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if name == "number":
        return isinstance(value, int | float) and not isinstance(value, bool)
    return isinstance(value, _TYPES[name])


def errors(value, schema: dict, path: str = "$") -> list[str]:
    """Every way ``value`` breaks ``schema``, as readable messages. Empty if it validates."""
    if "anyOf" in schema:
        tried = [errors(value, branch, path) for branch in schema["anyOf"]]
        if any(not found for found in tried):
            return []
        # Report the branch meant by the value's "type", if one names it.
        kind = value.get("type") if isinstance(value, dict) else None
        for branch, found in zip(schema["anyOf"], tried, strict=True):
            if kind in branch.get("properties", {}).get("type", {}).get("enum", []):
                return found
        return tried[0]
    names = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
    if not any(type_matches(value, name) for name in names):
        return [f"{path}: expected {'/'.join(names)}, got {type(value).__name__}"]
    found: list[str] = []
    if "enum" in schema and value not in schema["enum"]:
        found.append(f"{path}: {value!r} is not one of {schema['enum']}")
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            found.append(f"{path}: shorter than {schema['minLength']} characters")
        if "pattern" in schema and not re.fullmatch(schema["pattern"], value):
            found.append(f"{path}: {value!r} does not match {schema['pattern']!r}")
    if isinstance(value, list) and len(value) < schema.get("minItems", 0):
        found.append(f"{path}: fewer than {schema['minItems']} items")
    if isinstance(value, list) and len(value) > schema.get("maxItems", len(value)):
        found.append(f"{path}: more than {schema['maxItems']} items")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        found += [f"{path}: missing {key!r}" for key in required if key not in value]
        for key, item in value.items():
            if key in properties:
                found += errors(item, properties[key], f"{path}.{key}")
            elif schema.get("additionalProperties") is False:
                found.append(f"{path}: unexpected key {key!r}")
            elif isinstance(schema.get("additionalProperties"), dict):
                found += errors(item, schema["additionalProperties"], f"{path}.{key}")
    elif isinstance(value, list) and "items" in schema:
        for number, item in enumerate(value):
            found += errors(item, schema["items"], f"{path}[{number}]")
    return found


def validate_pack(pack: dict) -> None:
    """Raise ``ValueError`` listing every way ``pack`` breaks the schema."""
    problems = errors(pack, PACK_SCHEMA)
    if problems:
        raise ValueError("The pack does not match the schema:\n" + "\n".join(problems))
