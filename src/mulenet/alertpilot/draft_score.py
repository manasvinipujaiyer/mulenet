"""Score the drafted pattern names against the answer key, for prompt v1 and v2.

The two measures are the ones fixed in docs/alertpilot.md before any LLM output existed: the
false pattern rate on the alerts that are not laundering (the correct answer is "no clear
pattern") and pattern-naming accuracy on the laundering alerts. A format failure has no answer:
it counts as wrong for accuracy and as no claim for the false pattern rate, and both are also
given over the valid drafts alone.

It also reports how much of each laundering alert's attempt its pack shows: the share of the
attempt's transactions that appear anywhere in the pack. The alert is one of them and is always
shown, so the share without it is given too.

This reads the answer key file, the packs and the saved drafts. It reads no other label and no
pattern file, calls no model, and nothing that drafts imports it. The report holds counts only.

Run from the repository root: ``uv run python -m mulenet.alertpilot.draft_score``
"""

import json
import statistics
from collections import Counter
from pathlib import Path

from mulenet.alertpilot.answer_key import KEY_PATH
from mulenet.alertpilot.packs import PACKS_DIR
from mulenet.alertpilot.summary_schema import NO_PATTERN, PATTERN_NAMES
from mulenet.runtime import write_json

VERSIONS = ("v1", "v2")
DRAFTS_DIR = "data/alertpilot/drafts_{}"
REPORT_PATH = "reports/week16_scores.json"
FAILED = "format failure"


def share(part: int, whole: int) -> dict:
    return {"count": part, "of": whole, "rate": round(part / whole, 4) if whole else None}


def score(key: list[dict], answers: dict[int, str | None]) -> dict:
    """``answers`` maps each alert to its drafted pattern name, or ``None`` for a failure."""
    if {row["tx_index"] for row in key} != set(answers):
        raise ValueError("The drafts and the answer key do not cover the same alerts.")
    laundering = [r for r in key if r["is_laundering"]]
    others = [r for r in key if not r["is_laundering"]]
    if any(r["pattern_type"] not in PATTERN_NAMES for r in laundering):
        raise ValueError("A laundering alert has no listed pattern, so it cannot be scored.")
    named = [(r["pattern_type"], answers[r["tx_index"]]) for r in laundering]
    other_answers = [answers[r["tx_index"]] for r in others]
    right = sum(truth == answer for truth, answer in named)
    claimed = sum(answer not in (None, NO_PATTERN) for answer in other_answers)
    by_type = {}
    for name in PATTERN_NAMES:
        given = Counter(answer or FAILED for truth, answer in named if truth == name)
        by_type[name] = {"alerts": sum(given.values()), "answered": dict(sorted(given.items()))}
    return {
        "false_pattern_rate": {
            "all": share(claimed, len(others)),
            "valid_drafts_only": share(claimed, sum(a is not None for a in other_answers)),
        },
        "pattern_naming_accuracy": {
            "all": share(right, len(named)),
            "valid_drafts_only": share(right, sum(a is not None for _, a in named)),
        },
        "laundering_by_true_pattern": by_type,
    }


def baselines(key: list[dict]) -> dict:
    """What a fixed answer would score, with no model."""
    truths = Counter(r["pattern_type"] for r in key if r["is_laundering"])
    total = sum(truths.values())
    common, count = truths.most_common(1)[0]
    return {
        "always_fan_in": {
            "pattern_naming_accuracy": share(truths["FAN-IN"], total),
            "false_pattern_rate": 1.0,
        },
        "always_most_common_true_pattern": {
            "pattern": common,
            "pattern_naming_accuracy": share(count, total),
            "note": "chosen with the answer key, so it favours the baseline",
            "false_pattern_rate": 1.0,
        },
        "always_no_clear_pattern": {
            "pattern_naming_accuracy": share(0, total),
            "false_pattern_rate": 0.0,
        },
    }


def pack_transactions(pack: dict) -> set[int]:
    """Every transaction a pack lists: the alert and both accounts' context rows."""
    shown = {pack["alert"]["tx_index"]}
    for account in pack["accounts"]:
        for side in ("before", "after"):
            shown |= {row["tx_index"] for row in account["context"][side]}
    return shown


def spread(values: list[float]) -> dict:
    if not values:
        return {"alerts": 0, "median": None, "min": None, "max": None}
    return {
        "alerts": len(values),
        "median": round(statistics.median(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


def visibility(key: list[dict], shown: dict[int, set[int]]) -> dict:
    """The share of each laundering alert's attempt that its pack shows, by pattern type.

    Alerts of one attempt are each counted. The second measure leaves the alert itself out of
    both the attempt and the pack; an attempt of one transaction has no such share.
    """
    shares: dict[str, list[float]] = {}
    others: dict[str, list[float]] = {}
    for row in key:
        if not row["is_laundering"]:
            continue
        attempt = set(row["attempt_tx_index"])
        if row["tx_index"] not in attempt:
            raise ValueError("An alert is missing from its own attempt.")
        seen = attempt & shown[row["tx_index"]]
        rest = attempt - {row["tx_index"]}
        for name in (row["pattern_type"], "all"):
            shares.setdefault(name, []).append(len(seen) / len(attempt))
            others.setdefault(name, [])
            if rest:
                others[name].append(len(seen & rest) / len(rest))
    return {
        name: {"with_alert": spread(shares[name]), "without_alert": spread(others[name])}
        for name in sorted(shares)
    }


def read_answers(drafts_dir: str | Path) -> dict[int, str | None]:
    answers = {}
    for path in sorted(Path(drafts_dir).glob("draft_*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        draft = record["draft"]
        answers[record["tx_index"]] = draft["pattern"] if draft else None
    return answers


def main() -> None:
    key = json.loads(Path(KEY_PATH).read_text(encoding="utf-8"))["alerts"]
    shown = {}
    for path in Path(PACKS_DIR).glob("alert_*.json"):
        pack = json.loads(path.read_text(encoding="utf-8"))
        shown[pack["alert"]["tx_index"]] = pack_transactions(pack)
    result = {
        "scope": "Counts only, validation alerts. v2 was designed after v1's format failures.",
        "baselines": baselines(key),
        "attempt_share_in_pack": visibility(key, shown),
        "versions": {v: score(key, read_answers(DRAFTS_DIR.format(v))) for v in VERSIONS},
    }
    write_json(REPORT_PATH, result)
    for name, base in result["baselines"].items():
        print(
            f"{name}: accuracy {base['pattern_naming_accuracy']['rate']}, "
            f"false pattern rate {base['false_pattern_rate']}"
        )
    for version, scores in result["versions"].items():
        for measure in ("pattern_naming_accuracy", "false_pattern_rate"):
            for over, value in scores[measure].items():
                counts = f"{value['count']}/{value['of']} = {value['rate']}"
                print(f"{version} {measure} ({over}): {counts}")
    for name, shares in result["attempt_share_in_pack"].items():
        print(f"share of attempt in pack, {name}: {shares}")
    print(f"Written: {REPORT_PATH}")


if __name__ == "__main__":
    main()
