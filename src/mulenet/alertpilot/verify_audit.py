"""The audit of the claim checker: draw v2 claims, then compare a second reader's marks with it.

The auditor of the Week 17 sample was Claude in the planning chat. The result is agreement between
the code checker and a second AI reader, not human verification.

Run from the repository root, after ``verify``:

- ``uv run python -m mulenet.alertpilot.verify_audit --sample``: write 40 claims to
  ``data/alertpilot/audit_sample.csv``. Hide the two ``checker_*`` columns and fill ``my_mark``
  with supported, unsupported or uncheckable.
- ``uv run python -m mulenet.alertpilot.verify_audit --score``: add the agreement to the report.
  Run it again after ``verify``, which rewrites the report without it.
"""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from mulenet.alertpilot.verify import (
    DRAFTS_DIR,
    PACKS_DIR,
    REPORT_PATH,
    VERDICTS,
    check_claim,
    load_drafts,
    load_packs,
    read_cite,
    share,
)
from mulenet.runtime import write_json

SAMPLE_PATH = "data/alertpilot/audit_sample.csv"
SIZE, SEED, VERSION = 40, 0, "v2"
AUDITOR = "Claude (planning chat)"
MEASURES = "Agreement between the code checker and a second AI reader, not human verification."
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
    "checker_verdict",
    "checker_reason",
)


def all_claims(records: list[dict], packs: dict[int, dict]) -> dict[str, dict]:
    """Every claim of the valid drafts, by ``<alert>-<claim number>``."""
    claims = {}
    for record in records:
        if not record["draft"]:
            continue
        pack = packs[record["tx_index"]]
        for number, claim in enumerate(record["draft"]["claims"]):
            claims[f"{record['tx_index']}-{number}"] = {
                "claim": claim,
                "pack": pack,
                "checked": check_claim(claim, pack),
            }
    return claims


def draw(claims: dict[str, dict], size: int = SIZE, seed: int = SEED) -> list[str]:
    """Ids spread as evenly over the verdicts as their numbers allow, then shuffled."""
    groups = {
        v: sorted(i for i, c in claims.items() if c["checked"]["verdict"] == v) for v in VERDICTS
    }
    take = dict.fromkeys(VERDICTS, 0)
    while sum(take.values()) < min(size, len(claims)):
        open_groups = [v for v in VERDICTS if take[v] < len(groups[v])]
        take[min(open_groups, key=lambda v: take[v])] += 1
    chooser = random.Random(seed)
    chosen = [i for v in VERDICTS for i in chooser.sample(groups[v], take[v])]
    chooser.shuffle(chosen)
    return chosen


def sample_row(name: str, item: dict) -> dict:
    claim, pack = item["claim"], item["pack"]
    content = {}
    for cite in claim["cites"]:
        exists, rows, path, value = read_cite(pack, cite)
        content[cite] = (value if path is not None else rows[0]) if exists else "NOT IN THE PACK"
    return {
        "id": name,
        "alert": pack["alert"]["tx_index"],
        "alert_time": pack["alert"]["timestamp"],
        "claim_type": claim["type"],
        "value": claim["value"],
        "cites": "; ".join(claim["cites"]),
        "cited_content": json.dumps(content, ensure_ascii=False),
        "my_mark": "",
        "my_note": "",
        "checker_verdict": item["checked"]["verdict"],
        "checker_reason": item["checked"]["reason"],
    }


def write_sample(claims: dict[str, dict], path: str | Path) -> int:
    path = Path(path)
    if path.exists() and any(row["my_mark"].strip() for row in read_sample(path)):
        raise FileExistsError(f"{path} already holds marks. Move it before drawing again.")
    rows = [sample_row(i, claims[i]) for i in draw(claims)]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def read_sample(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def agreement(rows: list[dict], claims: dict[str, dict]) -> dict:
    """The auditor's marks against the checker's verdict, worked out again from the drafts."""
    marks = {r["id"]: r["my_mark"].strip().lower() for r in rows}
    bad = sorted(i for i, mark in marks.items() if mark not in VERDICTS)
    if bad:
        raise ValueError(f"Unmarked or unreadable marks: {', '.join(bad)}")
    if sorted(marks) != sorted(draw(claims)):
        raise ValueError("The rows are not the drawn sample.")
    checker = {i: claims[i]["checked"]["verdict"] for i in marks}
    by_verdict, weighted = {}, 0.0
    for name in VERDICTS:
        ids = [i for i in marks if checker[i] == name]
        by_verdict[name] = share(sum(marks[i] == name for i in ids), len(ids))
        if ids:
            population = sum(c["checked"]["verdict"] == name for c in claims.values())
            weighted += by_verdict[name]["rate"] * population / len(claims)
    notes = {r["id"]: r["my_note"] for r in rows}
    return {
        "auditor": AUDITOR,
        "measures": MEASURES,
        "sample": {"claims": len(marks), "seed": SEED, "version": VERSION},
        "agreement": share(sum(marks[i] == checker[i] for i in marks), len(marks)),
        "by_checker_verdict": by_verdict,
        "agreement_weighted_to_verdict_mix": round(weighted, 4),
        "sampled_by_type_and_verdict": {
            f"{kind} {verdict}": number
            for (kind, verdict), number in sorted(
                Counter((claims[i]["claim"]["type"], checker[i]) for i in marks).items()
            )
        },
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
    claims = all_claims(load_drafts(DRAFTS_DIR.format(VERSION)), load_packs(PACKS_DIR))
    if args.sample:
        print(f"Written: {write_sample(claims, SAMPLE_PATH)} claims in {SAMPLE_PATH}")
        return
    report = json.loads(Path(REPORT_PATH).read_text(encoding="utf-8"))
    report["audit"] = agreement(read_sample(SAMPLE_PATH), claims)
    write_json(REPORT_PATH, report)
    print(f"Agreement: {report['audit']['agreement']}. Written: {REPORT_PATH}")


if __name__ == "__main__":
    main()
