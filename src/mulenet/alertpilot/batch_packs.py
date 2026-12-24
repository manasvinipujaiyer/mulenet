"""Week 19: score a period with a saved model and build its evidence packs.

The saved model file is loaded, never refitted, and its SHA-256 must equal the hash recorded in
``reports/test_results.json`` before any row is read. Features are computed from the unlabelled
history exactly as ``mulenet.testrun`` computes them, because no feature file exists for the test
period. The packs are built by the Week 15 pack code, unchanged. This module reads no label.

- ``--split validation`` is the dry run: the second model's saved file, the validation period, the
  same ``t2`` as Weeks 15 to 18. With ``--compare data/alertpilot/packs_validation`` the 200 packs
  must equal the development packs byte for byte, which checks this code without opening the test
  split. It needs ``MULENET_OPEN_TEST`` unset (or anything else than ``1``).
- ``--split test`` is the batch: the headline model's saved file, the top 100 alerts of 9 and 10
  September. It needs ``MULENET_OPEN_TEST=1`` and refuses to write into a folder that holds packs.

Run from the repository root: ``uv run python -m mulenet.alertpilot.batch_packs --split test``
"""

import argparse
import json
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import polars as pl

from mulenet.alertpilot.packs import FIELDS, build_packs, load_history, summarise, write_packs
from mulenet.alertpilot.scoring import RESULTS_PATH, HashMismatch, top_alerts
from mulenet.data import PARQUET_PATH, SPLIT_PATH, read_boundaries, scan_history
from mulenet.features import INPUT_COLUMNS, compute_features
from mulenet.model import KEPT_FEATURES, features_matrix
from mulenet.runtime import sha256_file, write_json

ALERTS_PER_DAY = 100
PERIODS = {
    "validation": {
        "model": "second",
        "model_path": "data/alertpilot/second_seed0_validation_refit.txt",
        "days": None,
        "packs_dir": "data/alertpilot/packs_validation_w19check",
        "report": "data/alertpilot/w19_validation_check.json",
    },
    "test": {
        "model": "headline",
        "model_path": "models/attempt-1/test_headline_seed0.txt",
        "days": (date(2022, 9, 9), date(2022, 9, 10)),
        "packs_dir": "data/alertpilot/packs_test",
        "report": "reports/week19_packs.json",
    },
}
SCOPE = {
    "validation": "Dry run on validation (7-8 September), second model. Built from the data alone.",
    "test": "Test period, 9 and 10 September. Built from the transaction data alone.",
}


def expected_hash(model: str, results_path: str | Path = RESULTS_PATH) -> str:
    """The seed-0 hash of a model as recorded by the pre-registered test run."""
    results = json.loads(Path(results_path).read_text(encoding="utf-8"))
    return results["models"][model]["model_files"]["primary"]["seed_0"]["sha256"]


def check_model_file(path: str | Path, expected: str) -> str:
    """The file's SHA-256, or ``HashMismatch`` before anything is read or written."""
    found = sha256_file(path)
    if found != expected:
        raise HashMismatch(
            f"{path} has SHA-256 {found}, not the recorded {expected}. "
            "Nothing is scored. Stop and tell the project owner."
        )
    return found


def period_start(split: str, split_path: str | Path = SPLIT_PATH) -> datetime:
    t1, t2 = read_boundaries(split_path)
    return t1 if split == "validation" else t2


def pack_cutoff(split: str, parquet_path: str | Path, split_path: str | Path) -> datetime:
    """The ``t2`` the pack code is given: no row of the data is cut off for the test period."""
    if split == "validation":
        return read_boundaries(split_path)[1]
    last = scan_history(split, parquet_path, split_path).select(pl.col("timestamp").max())
    return last.collect().item() + timedelta(minutes=1)


def score_table(booster: lgb.Booster, table: pl.DataFrame) -> pl.DataFrame:
    """The table with the model's score of each row."""
    scores = booster.predict(features_matrix(table, KEPT_FEATURES))
    return table.with_columns(pl.Series("score", scores))


def rank_alerts(scored: pl.DataFrame, days: tuple[date, ...] | None, per_day: int) -> pl.DataFrame:
    """The top ``per_day`` of each day, ties by ``tx_index``, then only the chosen days."""
    alerts = top_alerts(scored, per_day)
    return alerts if days is None else alerts.filter(pl.col("day").is_in(list(days)))


def score_period(
    split: str,
    booster: lgb.Booster,
    days: tuple[date, ...] | None,
    parquet_path: str | Path = PARQUET_PATH,
    split_path: str | Path = SPLIT_PATH,
    per_day: int = ALERTS_PER_DAY,
) -> pl.DataFrame:
    """The alerts of a period, scored from features computed over the unlabelled history."""
    start = period_start(split, split_path)
    history = scan_history(split, parquet_path, split_path).select(INPUT_COLUMNS).collect()
    features = compute_features(history)
    period = history.select("tx_index", "timestamp").filter(pl.col("timestamp") >= start)
    table = period.join(
        features.select("tx_index", *KEPT_FEATURES), on="tx_index", how="inner", validate="1:1"
    ).sort("tx_index")
    if table.height != period.height:
        raise ValueError("The features do not cover the period.")
    del history, features
    return rank_alerts(score_table(booster, table), days, per_day)


def label_split(packs: list[dict], split: str) -> list[dict]:
    """The pack code writes ``"split": "validation"`` in every pack; say the real split."""
    for pack in packs:
        pack["split"] = split
    return packs


def compare_dirs(built: str | Path, reference: str | Path) -> dict:
    """Whether two folders hold the same pack files, byte for byte."""

    def hashes(folder: str | Path) -> dict[str, str]:
        return {p.name: sha256_file(p) for p in sorted(Path(folder).glob("alert_*.json"))}

    ours, theirs = hashes(built), hashes(reference)
    return {
        "built": len(ours),
        "reference": len(theirs),
        "only_built": sorted(ours.keys() - theirs.keys()),
        "only_reference": sorted(theirs.keys() - ours.keys()),
        "different": sorted(n for n in ours.keys() & theirs.keys() if ours[n] != theirs[n]),
        "identical": bool(ours) and ours == theirs,
    }


def run(
    split: str,
    packs_dir: str | Path,
    report_path: str | Path,
    parquet_path: str | Path = PARQUET_PATH,
    split_path: str | Path = SPLIT_PATH,
    results_path: str | Path = RESULTS_PATH,
) -> dict:
    """Check the model file, score the period, build and write the packs and the report."""
    spec = PERIODS[split]
    if any(Path(packs_dir).glob("alert_*.json")):
        raise FileExistsError(f"{packs_dir} holds packs. Build into an empty folder.")
    start = time.perf_counter()
    expected = expected_hash(spec["model"], results_path)
    sha = check_model_file(spec["model_path"], expected)
    booster = lgb.Booster(model_file=str(spec["model_path"]))
    alerts = score_period(split, booster, spec["days"], parquet_path, split_path)
    history = load_history(scan_history(split, parquet_path, split_path).select(FIELDS), alerts)
    t2 = pack_cutoff(split, parquet_path, split_path)
    packs = label_split(build_packs(alerts, history, t2, sha), split)
    write_packs(packs, packs_dir)
    check = {
        "model": spec["model"],
        "seed": 0,
        "file": str(spec["model_path"]),
        "expected_sha256": expected,
        "file_sha256": sha,
        "match": True,
        "t2_given_to_the_pack_code": t2.isoformat(),
    }
    report = {**summarise(packs, check, time.perf_counter() - start), "scope": SCOPE[split]}
    write_json(report_path, report)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=tuple(PERIODS), required=True)
    parser.add_argument("--packs-dir")
    parser.add_argument("--report")
    parser.add_argument("--compare", help="a folder of packs the new packs must equal")
    args = parser.parse_args(argv)
    spec = PERIODS[args.split]
    packs_dir = args.packs_dir or spec["packs_dir"]
    report_path = args.report or spec["report"]
    try:
        report = run(args.split, packs_dir, report_path)
    except HashMismatch as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from None
    print(f"Written: {report['packs']} packs in {packs_dir} and {report_path}")
    if args.compare:
        found = compare_dirs(packs_dir, args.compare)
        print(json.dumps(found, indent=2))
        if not found["identical"]:
            print("The packs are not identical to the reference. Stop.", file=sys.stderr)
            raise SystemExit(1)
        print("The packs are identical to the reference, byte for byte.")


if __name__ == "__main__":
    main()
