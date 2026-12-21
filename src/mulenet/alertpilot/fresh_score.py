"""Week 18, Step 5: pattern names on the fresh alerts, reported only.

This is the one Week 18 module that reads the fresh answer key. Run it after ``results``; nothing
is changed because of what it prints. Laundering alerts with no listed pattern have no true name,
so they are left out of the accuracy and counted.

Run from the repository root: ``uv run python -m mulenet.alertpilot.fresh_score``
"""

import json
from pathlib import Path

from mulenet.alertpilot.draft_score import baselines, read_answers, score
from mulenet.runtime import write_json

KEY_PATH = "data/alertpilot/answer_key_fresh.json"
RUN_DIR = "data/alertpilot/w18_fresh"
REPORT_PATH = "reports/week18_results.json"
VERSIONS = ("v2", "v3")


def pattern_names(key: list[dict], answers: dict[str, dict]) -> dict:
    unnamed = {r["tx_index"] for r in key if r["is_laundering"] and not r["pattern_type"]}
    scored = [r for r in key if r["tx_index"] not in unnamed]
    return {
        "laundering": sum(bool(r["is_laundering"]) for r in key),
        "laundering_with_no_listed_pattern_left_out": len(unnamed),
        "baselines": baselines(scored),
        "versions": {
            version: score(scored, {i: a for i, a in given.items() if i not in unnamed})
            for version, given in answers.items()
        },
    }


def main() -> None:
    key = json.loads(Path(KEY_PATH).read_text(encoding="utf-8"))["alerts"]
    report = json.loads(Path(REPORT_PATH).read_text(encoding="utf-8"))
    report["pattern_names"] = pattern_names(
        key, {v: read_answers(f"{RUN_DIR}/{v}") for v in VERSIONS}
    )
    write_json(REPORT_PATH, report)
    print(json.dumps(report["pattern_names"], indent=2))


if __name__ == "__main__":
    main()
