"""Week 18: measure v2, v3 and v3 with the retry on the same fresh alerts. No label is read.

Run from the repository root:

- ``uv run python -m mulenet.alertpilot.results --rescore``: check that the checker still gives
  v1 and v2 on the development packs exactly the Week 17 results.
- ``uv run python -m mulenet.alertpilot.results``: write ``reports/week18_results.json``.
"""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from mulenet.alertpilot import verify
from mulenet.alertpilot.filtering import filter_draft
from mulenet.runtime import write_json

FRESH_DIR = "data/alertpilot/packs_fresh"
RUN_DIR = "data/alertpilot/w18_fresh"
RESCORE_PATH = "data/alertpilot/w18_rescore.json"
REPORT_PATH = "reports/week18_results.json"
VERSIONS = ("v2", "v3", "v3_retry")
# Added by ``fresh_score`` and ``draft_hashes``, after this step.
LATER_SECTIONS = ("pattern_names", "draft_hashes", "pack_hashes")


def rescore(packs: dict[int, dict], drafts_dir: str = verify.DRAFTS_DIR) -> dict:
    """Whether today's checker reproduces the Week 17 report for v1 and v2."""
    week17 = json.loads(Path(verify.REPORT_PATH).read_text(encoding="utf-8"))
    return {
        v: verify.summarise(verify.load_drafts(drafts_dir.format(v)), packs) == week17[v]
        for v in verify.VERSIONS
    }


def filtered(records: list[dict], packs: dict[int, dict]) -> dict:
    valid = [r for r in records if r["draft"]]
    out = [filter_draft(r["draft"], packs[r["tx_index"]]) for r in valid]
    shown = [
        verify.check_claim(c, packs[r["tx_index"]])["verdict"]
        for r, o in zip(valid, out, strict=True)
        for c in o["claims"]
    ]
    return {
        "note": "The filter keeps only supported claims; every kept claim is checked again here.",
        "summaries": len(out),
        "unsupported_claims_shown": shown.count(verify.UNSUPPORTED),
        "uncheckable_claims_shown": shown.count(verify.UNCHECKABLE),
        "claims_kept": verify.share(
            sum(len(o["claims"]) for o in out), sum(o["claims_total"] for o in out)
        ),
        "sentences_kept": verify.share(
            sum(o["sentences_kept"] for o in out), sum(o["sentences_total"] for o in out)
        ),
        "empty_summaries": verify.share(sum(not o["sentences_kept"] for o in out), len(out)),
    }


def measure(records: list[dict], packs: dict[int, dict]) -> dict:
    """Counts only: the lists of alerts that ``verify`` keeps are reduced to their lengths."""
    result = verify.summarise(records, packs)
    result["after_alert"] = {k: len(v) for k, v in result["after_alert"].items()}
    claims = [
        verify.check_claim(c, packs[r["tx_index"]])
        for r in records
        if r["draft"]
        for c in r["draft"]["claims"]
    ]
    result["without_flow"] = verify.tally([c for c in claims if c["type"] != "flow"])
    result["format_failures_by_kind"] = dict(
        Counter(r["format_failure"]["kind"] for r in records if r["format_failure"])
    )
    seconds = [r["seconds"] for r in records]
    result["seconds_per_pack"] = {
        "median": statistics.median(seconds),
        "max": max(seconds),
        "total": round(sum(seconds), 1),
    }
    if "retry" in records[0]:
        result["retries"] = dict(sorted(Counter(r["retry"] for r in records).items()))
    result["filtered"] = filtered(records, packs)
    return result


def later_sections(path: str | Path) -> dict:
    """Sections that later steps add to the report, kept when this step is run again."""
    if not Path(path).exists():
        return {}
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: v for k, v in report.items() if k in LATER_SECTIONS}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rescore", action="store_true")
    args = parser.parse_args(argv)
    if args.rescore:
        same = rescore(verify.load_packs(verify.PACKS_DIR))
        write_json(RESCORE_PATH, same)
        print(f"Unchanged from Week 17: {same}")
        return
    packs = verify.load_packs(FRESH_DIR)
    versions = {}
    for version in VERSIONS:
        records = verify.load_drafts(f"{RUN_DIR}/{version}")
        if {r["tx_index"] for r in records} != set(packs):
            raise ValueError(f"{version} does not cover every fresh pack.")
        versions[version] = measure(records, packs)
    run = json.loads(Path(f"{RUN_DIR}/run.json").read_text(encoding="utf-8"))
    write_json(
        REPORT_PATH,
        {
            "scope": "200 validation alerts ranked 101-200 per day. No label is read here.",
            "v1_v2_development_results_unchanged": json.loads(
                Path(RESCORE_PATH).read_text(encoding="utf-8")
            ),
            "run": run,
            "versions": versions,
            **later_sections(REPORT_PATH),
        },
    )
    for name, result in versions.items():
        print(
            f"{name}: claims {result['overall']['claims']}, unsupported of checkable "
            f"{result['overall']['unsupported_of_checkable']['rate']}, uncheckable "
            f"{result['overall']['uncheckable']['rate']}"
        )
    print(f"Written: {REPORT_PATH}")


if __name__ == "__main__":
    main()
