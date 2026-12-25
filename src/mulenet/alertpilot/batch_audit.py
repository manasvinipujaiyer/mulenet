"""Week 19: the audit of the claims the filter shows, marked by a second AI reader.

The population is every claim of the valid v3 + retry drafts that the filter keeps (the claims the
checker marks supported). 20 are drawn with seed 0: the ids ``<tx_index>-<claim number>`` (the
number is the claim's place in the v3 + retry draft) are sorted by ``(tx_index, number)`` and
``random.Random(0).sample`` picks them. The sample file shows each claim and the data it cites and
**not** the checker's verdict or reason. Claude (planning chat) marked the Week 19 sample, not
the project owner: it is not a human check. The reader fills ``my_mark`` (supported, unsupported or
uncheckable) and, if wanted, ``my_note``. Scoring then compares the marks with the checker, which
is worked out again from the drafts, and reports the agreement and every disagreement.

This can find a claim marked supported that is not. It cannot find a claim wrongly left out,
because it samples only what the checker accepted. No label is read.

Run from the repository root, after ``batch_measure``:

- ``uv run python -m mulenet.alertpilot.batch_audit --sample``
- ``uv run python -m mulenet.alertpilot.batch_audit --score``  (after the marks are filled)
"""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from mulenet.alertpilot import verify
from mulenet.alertpilot.batch_measure import PACKS_DIR, REPORT_PATH, RUN_DIR, load_test_packs
from mulenet.alertpilot.filtering import claim_cites
from mulenet.alertpilot.verify import SUPPORTED, check_claim, read_cite, share
from mulenet.runtime import write_json

SIZE, SEED = 20, 0
VERSION = "v3_retry"
SAMPLE_PATH = "data/alertpilot/w19_audit_sample.csv"
MARKS = ("supported", "unsupported", "uncheckable")
AUDITOR = "Claude (planning chat), not the project owner"
MEASURES = (
    "Agreement between the code checker and a second AI reader, on claims the filter keeps. "
    "It cannot find a claim wrongly left out."
)
COLUMNS = (
    "id",
    "alert",
    "alert_time",
    "claim_type",
    "value",
    "cites",
    "cited_content",
    "my_mark",
    "my_note",
)


def kept_claims(records: list[dict], packs: dict[int, dict]) -> dict[str, dict]:
    """The claims the filter keeps, by ``<tx_index>-<claim number in the draft>``."""
    claims = {}
    for record in records:
        if not record["draft"]:
            continue
        pack = packs[record["tx_index"]]
        for number, claim in enumerate(record["draft"]["claims"]):
            checked = check_claim(claim, pack)
            if checked["verdict"] == SUPPORTED:
                name = f"{record['tx_index']}-{number}"
                claims[name] = {"claim": claim, "pack": pack, "checked": checked}
    return claims


def draw(ids, size: int = SIZE, seed: int = SEED) -> list[str]:
    ordered = sorted(ids, key=lambda i: tuple(int(part) for part in i.split("-")))
    return random.Random(seed).sample(ordered, min(size, len(ordered)))


def claim_value(claim: dict) -> str:
    """What the claim says: its value, or for a structured flow claim its fields."""
    if "value" in claim:
        return str(claim["value"])
    fields = {k: v for k, v in claim.items() if k not in ("type", "cites")}
    return json.dumps(fields, ensure_ascii=False)


def sample_row(name: str, item: dict) -> dict:
    claim, pack = item["claim"], item["pack"]
    cites = sorted(claim_cites(claim))
    content = {}
    for cite in cites:
        exists, rows, path, value = read_cite(pack, cite)
        content[cite] = (value if path is not None else rows[0]) if exists else "NOT IN THE PACK"
    return {
        "id": name,
        "alert": pack["alert"]["tx_index"],
        "alert_time": pack["alert"]["timestamp"],
        "claim_type": claim["type"],
        "value": claim_value(claim),
        "cites": "; ".join(cites),
        "cited_content": json.dumps(content, ensure_ascii=False),
        "my_mark": "",
        "my_note": "",
    }


def read_sample(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_sample(claims: dict[str, dict], path: str | Path) -> int:
    path = Path(path)
    if path.exists() and any(row["my_mark"].strip() for row in read_sample(path)):
        raise FileExistsError(f"{path} already holds marks. Move it before drawing again.")
    rows = [sample_row(i, claims[i]) for i in draw(claims)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def agreement(rows: list[dict], claims: dict[str, dict]) -> dict:
    """The reader's marks against the checker's verdicts, worked out again from the drafts."""
    marks = {r["id"]: r["my_mark"].strip().lower() for r in rows}
    bad = sorted(i for i, mark in marks.items() if mark not in MARKS)
    if bad:
        raise ValueError(f"Not marked supported, unsupported or uncheckable: {bad}")
    if set(marks) != set(draw(claims)):
        raise ValueError("The sample file is not the sample these drafts give. Nothing is scored.")
    notes = {r["id"]: r["my_note"] for r in rows}
    checker = {i: claims[i]["checked"]["verdict"] for i in marks}
    return {
        "auditor": AUDITOR,
        "measures": MEASURES,
        "sample": {
            "claims": len(marks),
            "seed": SEED,
            "version": f"{VERSION}, claims kept by the filter",
            "population": len(claims),
        },
        "agreement": share(sum(marks[i] == checker[i] for i in marks), len(marks)),
        "marks": dict(sorted(Counter(marks.values()).items())),
        "disagreements": [
            {
                "id": i,
                "claim_type": claims[i]["claim"]["type"],
                "checker": checker[i],
                "reason": claims[i]["checked"]["reason"],
                "mark": marks[i],
                "note": notes[i],
            }
            for i in sorted(marks)
            if marks[i] != checker[i]
        ],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--sample", action="store_true")
    action.add_argument("--score", action="store_true")
    args = parser.parse_args(argv)
    claims = kept_claims(verify.load_drafts(f"{RUN_DIR}/{VERSION}"), load_test_packs(PACKS_DIR))
    if args.sample:
        print(f"Written: {write_sample(claims, SAMPLE_PATH)} claims in {SAMPLE_PATH}")
        return
    report = json.loads(Path(REPORT_PATH).read_text(encoding="utf-8"))
    report["audit"] = agreement(read_sample(SAMPLE_PATH), claims)
    write_json(REPORT_PATH, report)
    print(f"Agreement: {report['audit']['agreement']}. Written: {REPORT_PATH}")


if __name__ == "__main__":
    main()
