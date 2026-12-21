"""Check every claim of the saved drafts against its evidence pack, by fixed rules.

The rules are written in docs/alertpilot.md ("Week 17"), and this module follows them. It reads
drafts and packs only: no label, pattern file or answer key, and it calls no model.

Run from the repository root:

- ``uv run python -m mulenet.alertpilot.verify``: check v1 and v2, write the report.
- ``uv run python -m mulenet.alertpilot.verify_audit``: the audit (see that module).
"""

import argparse
import json
import re
from collections import Counter
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from mulenet.alertpilot.schema import validate_pack
from mulenet.alertpilot.summary_schema import CITE, CLAIM_TYPES, INLINE_CITE, sentences
from mulenet.runtime import write_json

# Repeated here, not imported from ``packs``, which loads the model and pattern code.
PACKS_DIR = "data/alertpilot/packs_validation"
VERSIONS = ("v1", "v2")
DRAFTS_DIR = "data/alertpilot/drafts_{}"
REPORT_PATH = "reports/week17_verify.json"

SUPPORTED, UNSUPPORTED, UNCHECKABLE = "supported", "unsupported", "uncheckable"
VERDICTS = (SUPPORTED, UNSUPPORTED, UNCHECKABLE)

SIDES = ("before", "after")
ROW_FIELDS = (
    "tx_index",
    "timestamp",
    "sender_key",
    "receiver_key",
    "amount_paid",
    "payment_currency",
    "amount_received",
    "receiving_currency",
    "payment_format",
    "is_self_transfer",
)
CURRENCIES = (
    "Australian Dollar",
    "Bitcoin",
    "Brazil Real",
    "Canadian Dollar",
    "Euro",
    "Mexican Peso",
    "Ruble",
    "Rupee",
    "Saudi Riyal",
    "Shekel",
    "Swiss Franc",
    "UK Pound",
    "US Dollar",
    "Yen",
    "Yuan",
)
TOTALS = ("total_in_by_currency", "total_out_by_currency", "total_by_currency")
COUNT_PATH = re.compile(
    r"\.(distinct_counterparties_(in|out)|self_transfers\.count|window\.transactions"
    r"|left_out\.(before|after)|features\.fan_(in|out)_[17]d)$"
)
ROW_WORDS = re.compile(r"(transactions?|transfers?|payments?|rows?)")
KEY = r"\b\d{3,}:[0-9A-Z]{6,}\b"
NUMBER = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
UNIT = r"(minute|minutes|hour|hours)"
AFTER_WORDS = (
    "at the time of the alert",
    "at the alert time",
    "at alert time",
    "when the alert",
    "before the alert",
    "prior to the alert",
    "leading up to",
    "already",
    "previously",
    "triggered",
    "prompted",
    "because",
    "led to",
)
AFTER_PATTERN = re.compile(r"\b(" + "|".join(AFTER_WORDS) + r")\b", re.IGNORECASE)
BRACKET = re.compile(r"\[(?:tx|field):(?:[^\[\]]|\[\d+\])*\]")
AFTER_STOP = re.compile(rf"([.!?])((?:\s*\[(?:{CITE})\])+)")
MISSING = object()


def resolve(pack: dict, path: str):
    """The value at a field path, or ``MISSING``."""
    node = pack
    for segment in path.split("."):
        found = re.fullmatch(r"([^\[\]]+)(?:\[(\d+)\])?", segment)
        if not found or not isinstance(node, dict) or found[1] not in node:
            return MISSING
        node = node[found[1]]
        if found[2] is not None:
            if not isinstance(node, list) or int(found[2]) >= len(node):
                return MISSING
            node = node[int(found[2])]
    return node


def context_rows(pack: dict, sides: tuple[str, ...] = SIDES) -> list[dict]:
    return [r for a in pack["accounts"] for side in sides for r in a["context"][side]]


def alert_as_row(pack: dict) -> dict:
    return {**{name: pack["alert"][name] for name in ROW_FIELDS}, "minutes_from_alert": 0}


def read_cite(pack: dict, cite: str) -> tuple[bool, list[dict], str | None, object]:
    """Whether the cite exists, the rows it cites, its field path and the field's value."""
    kind, _, rest = cite.partition(":")
    if kind == "tx":
        rows = [r for r in [alert_as_row(pack), *context_rows(pack)] if str(r["tx_index"]) == rest]
        return bool(rows), rows[:1], None, None
    value = resolve(pack, rest)
    if value is MISSING:
        return False, [], rest, None
    rows: list[dict] = []
    row_path = re.match(r"accounts\[\d+\]\.context\.(?:before|after)\[\d+\]", rest)
    if row_path:
        rows = [resolve(pack, row_path[0])]
    elif re.fullmatch(r"accounts\[\d+\]\.context\.(before|after)", rest):
        rows = list(value)
    elif rest.startswith("alert.") and rest.removeprefix("alert.") in ROW_FIELDS:
        rows = [alert_as_row(pack)]
    return True, rows, rest, value


def cited(pack: dict, cites: list[str]) -> tuple[bool, list[dict], dict]:
    """All cites exist, the distinct cited rows, and the cited field values by path."""
    every, rows, fields = True, {}, {}
    for cite in cites:
        exists, found, path, value = read_cite(pack, cite)
        every &= exists
        rows.update({r["tx_index"]: r for r in found})
        if exists and path is not None:
            fields[path] = value
    return every, list(rows.values()), fields


def money(value) -> Decimal:
    return Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def parse_amount(value) -> tuple[float, str | None] | None:
    if isinstance(value, int | float):
        return float(value), None
    text, currency = value.strip(), None
    # Longest first, so "US Dollar" is not read as part of another name.
    for name in sorted(CURRENCIES, key=len, reverse=True):
        found = re.fullmatch(rf"(?:{name}s?\s+(.+)|(.+?)\s+{name}s?)", text, re.IGNORECASE)
        if found:
            text, currency = found[1] or found[2], name
            break
    if not re.fullmatch(NUMBER, text):
        return None
    return float(text.replace(",", "")), currency


def amounts(rows: list[dict], fields: dict) -> list[tuple[float, str]]:
    found = []
    for row in rows:
        found.append((row["amount_paid"], row["payment_currency"]))
        found.append((row["amount_received"], row["receiving_currency"]))
    for path, value in fields.items():
        parts = path.split(".")
        if len(parts) >= 2 and parts[-2] in TOTALS and isinstance(value, int | float):
            found.append((value, parts[-1]))
        elif parts[-1] in TOTALS and isinstance(value, dict):
            found.extend((amount, currency) for currency, amount in value.items())
    return found


def check_amount(value, rows, fields, pack) -> tuple[str, str, dict]:
    parsed = parse_amount(value)
    if parsed is None:
        return UNCHECKABLE, "unparsed", {}
    number, currency = parsed
    notes = {"no_currency": currency is None}
    found = amounts(rows, fields)
    if not found:
        return UNSUPPORTED, "no_cited_row", notes
    same = [(a, c) for a, c in found if money(a) == money(number)]
    if same:
        if currency is None or any(c.lower() == currency.lower() for _, c in same):
            return SUPPORTED, "match", notes
        return UNSUPPORTED, "currency_mismatch", notes
    notes["near_miss"] = any(
        a and abs(number - a) <= 0.01 * abs(a)
        for a, c in found
        if currency is None or c.lower() == currency.lower()
    )
    return UNSUPPORTED, "amount_mismatch", notes


def minute(text: str) -> datetime | None:
    if not re.fullmatch(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d(:\d\d)?", text):
        return None
    try:
        return datetime.fromisoformat(text).replace(second=0)
    except ValueError:
        return None


def check_time(value, rows, fields, pack) -> tuple[str, str, dict]:
    text = str(value).strip().rstrip(".")
    stamp = minute(text)
    if stamp:
        stamps = [r["timestamp"] for r in rows]
        stamps += [v for v in fields.values() if isinstance(v, str)]
        if not stamps:
            return UNSUPPORTED, "no_cited_row", {}
        return verdict(any(minute(s) == stamp for s in stamps), "time_mismatch")
    within = re.fullmatch(
        rf"within (\d+) {UNIT}(?: (of|before|after)(?: the)? alert)?", text, re.IGNORECASE
    )
    if within:
        limit = int(within[1]) * (60 if within[2].lower().startswith("hour") else 1)
        others = [r for r in rows if r["tx_index"] != pack["alert"]["tx_index"]]
        if not others:
            return UNSUPPORTED, "no_cited_row", {}
        side = (within[3] or "of").lower()
        low, high = {"of": (-limit, limit), "before": (-limit, 0), "after": (0, limit)}[side]
        return verdict(all(low <= r["minutes_from_alert"] <= high for r in others), "time_mismatch")
    offset = re.fullmatch(rf"(\d+) {UNIT} (before|after)(?: the)? alert", text, re.IGNORECASE)
    if offset:
        size = int(offset[1]) * (60 if offset[2].lower().startswith("hour") else 1)
        wanted = -size if offset[3].lower() == "before" else size
    elif re.fullmatch(r"-?\d+(\.0+)?", text):
        wanted = int(float(text))
    else:
        return UNCHECKABLE, "unparsed", {}
    offsets = [r["minutes_from_alert"] for r in rows]
    since = [
        v for path, v in fields.items() if path.endswith("minutes_since_last_in") and v is not None
    ]
    if not offsets and not since:
        return UNSUPPORTED, "no_cited_row", {}
    # "Since last in" is a positive number of minutes before the alert.
    return verdict(wanted in offsets or abs(wanted) in since, "time_mismatch")


def verdict(holds: bool, reason: str) -> tuple[str, str, dict]:
    return (SUPPORTED, "match", {}) if holds else (UNSUPPORTED, reason, {})


def known_keys(pack: dict) -> set[str]:
    rows = [alert_as_row(pack), *context_rows(pack)]
    return {r[side] for r in rows for side in ("sender_key", "receiver_key")}


def check_account(value, rows, fields, pack) -> tuple[str, str, dict]:
    text = str(value).strip()
    if not (re.fullmatch(KEY, text) or text in known_keys(pack)):
        return UNCHECKABLE, "unparsed", {}
    keys = {r[side] for r in rows for side in ("sender_key", "receiver_key")}
    keys |= {v for v in fields.values() if isinstance(v, str)}
    if not keys:
        return UNSUPPORTED, "no_cited_row", {}
    return verdict(text in keys, "account_mismatch")


def check_count(value, rows, fields, pack) -> tuple[str, str, dict]:
    found = re.fullmatch(r"(\d+)(?:\.0+)?(?:\s+([A-Za-z][A-Za-z -]*?))?\.?", str(value).strip())
    if not found:
        return UNCHECKABLE, "unparsed", {}
    number, words = int(found[1]), found[2]
    counts = [v for path, v in fields.items() if COUNT_PATH.search(f".{path}") and v is not None]
    if counts:
        return verdict(number in counts, "count_mismatch")
    if words and not ROW_WORDS.fullmatch(words.lower()):
        return UNCHECKABLE, "unparsed", {}
    if not rows:
        return UNSUPPORTED, "no_cited_row", {}
    return verdict(number == len(rows), "count_mismatch")


def parse_flow(text: str) -> tuple[str | None, str | None] | None:
    """The sender and receiver a flow names (one may be ``None``), or ``None`` if unclear."""
    if re.search(r"\b(not|no|never|between|and back)\b|<", text, re.IGNORECASE):
        return None
    keys = list(re.finditer(KEY, text))
    if not 1 <= len(keys) <= 2:
        return None
    roles = []
    for number, key in enumerate(keys):
        start = keys[number - 1].end() if number else 0
        end = keys[number + 1].start() if number + 1 < len(keys) else len(text)
        before, after = text[start : key.start()].lower(), text[key.end() : end].lower()
        found = set()
        if re.search(r"(\bfrom|\bsender)\s*(account\s*)?$", before):
            found.add("sender")
        if re.search(r"(\bto|\breceiver|\bpaid|\bpays|->|→)\s*(account\s*)?$", before):
            found.add("receiver")
        if re.match(r"\s*(sent|sends|paid|pays|transferred|transfers|->|→)", after):
            found.add("sender")
        if re.match(r"\s*(received|receives)", after):
            found.add("receiver")
        if len(found) != 1:
            return None
        roles.append(found.pop())
    if len(set(roles)) != len(roles):
        return None
    named = dict(zip(roles, (k[0] for k in keys), strict=True))
    return named.get("sender"), named.get("receiver")


def check_flow(value, rows, fields, pack) -> tuple[str, str, dict]:
    parsed = parse_flow(str(value))
    if parsed is None:
        return UNCHECKABLE, "unparsed", {}
    if not rows:
        return UNSUPPORTED, "no_cited_row", {}
    sender, receiver = parsed
    holds = any(
        sender in (None, r["sender_key"]) and receiver in (None, r["receiver_key"]) for r in rows
    )
    return verdict(holds, "flow_mismatch")


def check_flow_fields(claim: dict, pack: dict) -> tuple[str, str, dict]:
    """A structured flow claim (v3): both accounts, the amount and the currency of one row."""
    rows = [
        r for r in [alert_as_row(pack), *context_rows(pack)] if r["tx_index"] == claim["tx_index"]
    ]
    if not rows:
        return UNSUPPORTED, "missing_cite", {}
    row = rows[0]
    if (claim["from_account"], claim["to_account"]) != (row["sender_key"], row["receiver_key"]):
        return UNSUPPORTED, "flow_mismatch", {}
    found = amounts([row], {})
    same = [c for a, c in found if money(a) == money(claim["amount"])]
    if not same:
        near = any(a and abs(claim["amount"] - a) <= 0.01 * abs(a) for a, _ in found)
        return UNSUPPORTED, "amount_mismatch", {"near_miss": near}
    if claim["currency"].lower() not in (c.lower() for c in same):
        return UNSUPPORTED, "currency_mismatch", {}
    return SUPPORTED, "match", {}


CHECKS = {
    "amount": check_amount,
    "time": check_time,
    "account": check_account,
    "count": check_count,
    "flow": check_flow,
}


def check_claim(claim: dict, pack: dict) -> dict:
    exists, rows, fields = cited(pack, claim["cites"])
    structured = claim["type"] == "flow" and "tx_index" in claim
    if structured:  # The row named by tx_index counts as cited.
        named = read_cite(pack, f"tx:{claim['tx_index']}")[1]
        rows = list({r["tx_index"]: r for r in [*rows, *named]}.values())
    notes: dict = {}
    if not exists:
        result, reason = UNSUPPORTED, "missing_cite"
    elif claim["type"] == "pattern":
        result, reason = UNCHECKABLE, "pattern"
    elif structured:
        result, reason, notes = check_flow_fields(claim, pack)
    else:
        result, reason, notes = CHECKS[claim["type"]](claim["value"], rows, fields, pack)
    later = {r["tx_index"] for r in context_rows(pack, ("after",))}
    return {
        "type": claim["type"],
        "verdict": result,
        "reason": reason,
        "near_miss": notes.get("near_miss", False),
        "no_currency": notes.get("no_currency", False),
        "cites_after_row": any(r["tx_index"] in later for r in rows),
    }


def check_summary(summary: str, pack: dict) -> dict:
    """Citations in the summary text, and sentences that put after-alert rows at the alert."""
    brackets = BRACKET.findall(summary)
    missing = sum(not (INLINE_CITE.fullmatch(b) and read_cite(pack, b[1:-1])[0]) for b in brackets)
    late = sum(len(BRACKET.findall(m[2])) for m in AFTER_STOP.finditer(summary))
    moved = AFTER_STOP.sub(lambda m: f"{m[2]}{m[1]}", summary)
    later = {r["tx_index"] for r in context_rows(pack, ("after",))}
    flagged = []
    for sentence in sentences(moved):
        rows = cited(pack, [b[1:-1] for b in INLINE_CITE.findall(sentence)])[1]
        words = AFTER_PATTERN.search(INLINE_CITE.sub("", sentence))
        if words and any(r["tx_index"] in later for r in rows):
            flagged.append({"phrase": words[0].lower(), "sentence": sentence})
    return {
        "citations": len(brackets),
        "missing": missing,
        "after_full_stop": late,
        "flagged": flagged,
    }


def share(part: int, whole: int) -> dict:
    return {"count": part, "of": whole, "rate": round(part / whole, 4) if whole else None}


def tally(claims: list[dict]) -> dict:
    counts = Counter(c["verdict"] for c in claims)
    return {
        "claims": len(claims),
        **{name: share(counts[name], len(claims)) for name in VERDICTS},
        "unsupported_of_checkable": share(
            counts[UNSUPPORTED], counts[SUPPORTED] + counts[UNSUPPORTED]
        ),
    }


def summarise(records: list[dict], packs: dict[int, dict]) -> dict:
    valid = [r for r in records if r["draft"]]
    claims, summaries, after_claims, unsupported_drafts = [], [], [], 0
    for record in valid:
        alert = record["tx_index"]
        pack = packs[alert]
        checked = [check_claim(c, pack) for c in record["draft"]["claims"]]
        claims += checked
        unsupported_drafts += any(c["verdict"] == UNSUPPORTED for c in checked)
        after_claims += [
            {"alert": alert, "claim": n, "type": c["type"], "verdict": c["verdict"]}
            for n, c in enumerate(checked)
            if c["cites_after_row"]
        ]
        summaries.append({"alert": alert, **check_summary(record["draft"]["summary"], pack)})
    flags = [{"alert": s["alert"], **f} for s in summaries for f in s["flagged"]]
    return {
        "drafts": {"all": len(records), "valid": len(valid), "failures": len(records) - len(valid)},
        "overall": tally(claims),
        "by_type": {t: tally([c for c in claims if c["type"] == t]) for t in CLAIM_TYPES},
        "reasons": dict(sorted(Counter(c["reason"] for c in claims).items())),
        "near_miss_amounts": sum(c["near_miss"] for c in claims),
        "amounts_without_currency": sum(c["no_currency"] for c in claims),
        "drafts_with_an_unsupported_claim": share(unsupported_drafts, len(valid)),
        "summary_citations": {
            "citations": sum(s["citations"] for s in summaries),
            "missing_from_pack": sum(s["missing"] for s in summaries),
            "placed_after_full_stop": sum(s["after_full_stop"] for s in summaries),
            "drafts_with_a_missing_citation": share(
                sum(s["missing"] > 0 for s in summaries), len(valid)
            ),
        },
        "after_alert": {
            "claims_citing_after_rows": after_claims,
            "flagged_sentences": [{k: f[k] for k in ("alert", "phrase")} for f in flags],
        },
    }


def load_packs(packs_dir: str | Path) -> dict[int, dict]:
    packs = {}
    for path in sorted(Path(packs_dir).glob("alert_*.json")):
        pack = json.loads(path.read_text(encoding="utf-8"))
        validate_pack(pack)
        if pack["split"] != "validation":
            raise ValueError("Only validation packs are checked.")
        packs[pack["alert"]["tx_index"]] = pack
    if not packs:
        raise FileNotFoundError(f"No packs in {packs_dir}.")
    return packs


def load_drafts(drafts_dir: str | Path) -> list[dict]:
    files = sorted(Path(drafts_dir).glob("draft_*.json"))
    if not files:
        raise FileNotFoundError(f"No drafts in {drafts_dir}.")
    return [json.loads(f.read_text(encoding="utf-8")) for f in files]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    packs = load_packs(PACKS_DIR)
    versions = {v: summarise(load_drafts(DRAFTS_DIR.format(v)), packs) for v in VERSIONS}
    write_json(
        REPORT_PATH,
        {"scope": "Claims against packs, validation alerts. No label is read.", **versions},
    )
    for name, result in versions.items():
        overall = result["overall"]
        print(
            f"{name}: {overall['claims']} claims, unsupported of checkable "
            f"{overall['unsupported_of_checkable']['rate']}, uncheckable "
            f"{overall['uncheckable']['rate']}"
        )
    print(f"Written: {REPORT_PATH}")


if __name__ == "__main__":
    main()
