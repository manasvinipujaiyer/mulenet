"""Week 19: every pre-registered measure of the test-period batch, in one report.

Reads the saved drafts, the 200 test packs and, for the first time, the answer key, and writes
``reports/week19_batch.json``: counts only, plus the hashes that identify the drafts, packs and key
(all kept outside git). The claim measures are Week 18's (``results.measure``) applied to v2, v3 and
v3 + retry; the pattern measures are Week 18's (``fresh_score.pattern_names``) with a bootstrap
interval whose unit is the attempt. It also checks that the alerts are the ones in
``reports/test_results.json``: the laundering counts of the two days must equal its ``caught``
counts for the headline model. A mismatch is reported and the command exits with an error.

Run from the repository root, after every draft is saved:
``uv run python -m mulenet.alertpilot.batch_measure``
"""

import json
import sys
from pathlib import Path

import numpy as np

from mulenet.alertpilot import verify
from mulenet.alertpilot.batch_packs import expected_hash
from mulenet.alertpilot.draft_hashes import file_hash, hash_version
from mulenet.alertpilot.draft_score import read_answers
from mulenet.alertpilot.fresh_score import pattern_names
from mulenet.alertpilot.results import measure
from mulenet.alertpilot.schema import validate_pack
from mulenet.alertpilot.summary_schema import NO_PATTERN
from mulenet.runtime import write_json

PACKS_DIR = "data/alertpilot/packs_test"
RUN_DIR = "data/alertpilot/w19_batch"
KEY_PATH = "data/alertpilot/answer_key_test.json"
TEST_RESULTS = "reports/test_results.json"
REPORT_PATH = "reports/week19_batch.json"
VERSIONS = ("v2", "v3", "v3_retry")
MODEL = "headline"
DAYS = ("2022-09-09", "2022-09-10")
RESAMPLES, SEED = 1000, 0
KEPT_SECTIONS = ("audit",)


def load_test_packs(packs_dir: str | Path) -> dict[int, dict]:
    """The validated test-period packs by alert. ``verify.load_packs`` only reads validation."""
    packs = {}
    for path in sorted(Path(packs_dir).glob("alert_*.json")):
        pack = json.loads(path.read_text(encoding="utf-8"))
        validate_pack(pack)
        if pack["split"] != "test":
            raise ValueError("Only test-period packs are measured here.")
        packs[pack["alert"]["tx_index"]] = pack
    if not packs:
        raise FileNotFoundError(f"No packs in {packs_dir}.")
    return packs


def laundering_check(key: list[dict], expected: dict) -> dict:
    """The laundering alerts of each day against ``caught`` in the test results."""
    found = {}
    for row in key:
        found[row["day"]] = found.get(row["day"], 0) + int(bool(row["is_laundering"]))
    days = {}
    for day, record in expected.items():
        days[day] = {"found": found.get(day), "expected": record["caught"]}
        days[day]["match"] = days[day]["found"] == days[day]["expected"]
    extra = sorted(set(found) - set(expected))
    every_day_matches = all(d["match"] for d in days.values())
    return {
        "by_day": days,
        "days_not_in_the_results": extra,
        "match": every_day_matches and not extra,
    }


def interval(values: list[float]) -> list[float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return [round(float(low), 4), round(float(high), 4)]


def bootstrap(
    key: list[dict],
    answers: dict[int, str | None],
    valid_only: bool = False,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> dict:
    """95% percentile intervals for pattern-naming accuracy and the false-pattern rate.

    The unit of the accuracy is the **attempt**: all of its laundering alerts in a listed pattern
    are resampled together. Alerts that are not laundering are one unit each. With
    ``valid_only`` the alerts whose draft failed the format are left out.
    """

    def keep(row: dict) -> bool:
        return not valid_only or answers[row["tx_index"]] is not None

    by_attempt: dict[object, list[bool]] = {}
    for row in key:
        if row["is_laundering"] and row["pattern_type"] and keep(row):
            right = answers[row["tx_index"]] == row["pattern_type"]
            by_attempt.setdefault(row["attempt_id"], []).append(right)
    others = [
        answers[r["tx_index"]] not in (None, NO_PATTERN)
        for r in key
        if not r["is_laundering"] and keep(r)
    ]
    rng = np.random.default_rng(seed)
    units = np.array([[sum(v), len(v)] for v in by_attempt.values()], dtype=float)
    claimed = np.array(others, dtype=float)
    accuracy, false_rate = [], []
    for _ in range(resamples):
        if len(units):
            pick = units[rng.integers(0, len(units), len(units))]
            accuracy.append(pick[:, 0].sum() / pick[:, 1].sum())
        if len(claimed):
            false_rate.append(claimed[rng.integers(0, len(claimed), len(claimed))].mean())
    return {
        "attempts": len(units),
        "non_laundering_alerts": len(claimed),
        "resamples": resamples,
        "seed": seed,
        "accuracy_ci95": interval(accuracy) if accuracy else None,
        "false_pattern_rate_ci95": interval(false_rate) if false_rate else None,
    }


def hashes(run_dir: str | Path, packs_dir: str | Path, key_path: str | Path) -> dict:
    packs = hash_version(packs_dir, "alert_*.json")
    return {
        "drafts": {v: hash_version(f"{run_dir}/{v}") for v in VERSIONS},
        "packs": {"packs": packs["drafts"], **{k: v for k, v in packs.items() if k != "drafts"}},
        "answer_key_sha256": file_hash(Path(key_path)),
    }


def kept_sections(path: str | Path) -> dict:
    """Sections added to the report after this step (the audit), kept when it is run again."""
    if not Path(path).exists():
        return {}
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: v for k, v in report.items() if k in KEPT_SECTIONS}


def build_report(
    packs_dir: str | Path = PACKS_DIR,
    run_dir: str | Path = RUN_DIR,
    key_path: str | Path = KEY_PATH,
    results_path: str | Path = TEST_RESULTS,
) -> dict:
    packs = load_test_packs(packs_dir)
    versions, answers = {}, {}
    for version in VERSIONS:
        records = verify.load_drafts(f"{run_dir}/{version}")
        if {r["tx_index"] for r in records} != set(packs):
            raise ValueError(f"{version} does not cover every test pack.")
        versions[version] = measure(records, packs)
        answers[version] = read_answers(f"{run_dir}/{version}")
    key = json.loads(Path(key_path).read_text(encoding="utf-8"))["alerts"]
    if {r["tx_index"] for r in key} != set(packs):
        raise ValueError("The answer key does not cover every test pack.")
    results = json.loads(Path(results_path).read_text(encoding="utf-8"))
    expected_days = {d: results["models"][MODEL]["alerts"][d] for d in DAYS}
    patterns = pattern_names(key, answers)
    for version in VERSIONS:
        patterns["versions"][version]["intervals"] = {
            "all_drafts": bootstrap(key, answers[version]),
            "valid_drafts_only": bootstrap(key, answers[version], valid_only=True),
        }
    return {
        "scope": "200 test-period alerts: top 100 of 9 and of 10 September, headline model.",
        "model_sha256": expected_hash(MODEL, results_path),
        "checks": {
            "laundering_by_day_against_test_results": laundering_check(key, expected_days),
        },
        "run": json.loads(Path(f"{run_dir}/run.json").read_text(encoding="utf-8")),
        "versions": versions,
        "pattern_names": patterns,
        "hashes": hashes(run_dir, packs_dir, key_path),
    }


def main() -> None:
    report = {**build_report(), **kept_sections(REPORT_PATH)}
    write_json(REPORT_PATH, report)
    for name, result in report["versions"].items():
        overall = result["overall"]
        print(
            f"{name}: claims {overall['claims']}, unsupported of checkable "
            f"{overall['unsupported_of_checkable']['rate']}, uncheckable "
            f"{overall['uncheckable']['rate']}"
        )
    print(f"Written: {REPORT_PATH}")
    check = report["checks"]["laundering_by_day_against_test_results"]
    if not check["match"]:
        print(f"The laundering counts do not match the test results: {check}", file=sys.stderr)
        print("Stop and tell the project owner.", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
