"""The temporal train, validation and test split, chosen by whole days.

The method reimplements the split in IBM's Multi-GNN repository (Apache-2.0),
``data_loading.py`` at the commit in ``REFERENCE``.

The command below counts rows and laundering transactions in every split,
including test, so it needs MULENET_OPEN_TEST=1 and is meant to run once.
Run from the repository root: ``uv run python -m mulenet.split``
"""

import argparse
import itertools
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from mulenet.guards import SPLITS, check_split, refuse_li
from mulenet.runtime import peak_memory_mb, sha256_file, write_json

TARGET_SHARES = (0.6, 0.2, 0.2)
MICROSECONDS_PER_DAY = 86_400 * 1_000_000
REFERENCE = (
    "https://github.com/IBM/Multi-GNN/blob/"
    "252b0252afca109d1d216c411c59ff70753b25fc/data_loading.py"
)


@dataclass(frozen=True)
class Boundaries:
    """Day windows are 24 hours long and start at the earliest transaction."""

    anchor: datetime
    daily_transactions: list[int]
    t1_day: int
    t2_day: int

    @property
    def t1(self) -> datetime:
        return self.anchor + timedelta(days=self.t1_day)

    @property
    def t2(self) -> datetime:
        return self.anchor + timedelta(days=self.t2_day)


def choose_split_days(daily_transactions: Sequence[int]) -> tuple[int, int]:
    """Return the first validation day and the first test day.

    Every pair of days ``i < j`` is scored by the largest relative error of the
    three splits' transaction shares against 60/20/20. The lowest score wins, and
    among equal scores the first pair tried (smallest ``i``, then ``j``).
    """
    totals = np.array(daily_transactions)
    best_pair = None
    best_score = None
    for i, j in itertools.combinations(range(len(totals)), 2):
        parts = [totals[:i].sum(), totals[i:j].sum(), totals[j:].sum()]
        total = np.sum(parts)
        score = max(
            abs(part / total - target) / target
            for part, target in zip(parts, TARGET_SHARES, strict=True)
        )
        if best_score is None or score < best_score:
            best_pair, best_score = (i, j), score

    if best_pair is None:
        raise ValueError("At least two days are needed to split.")
    i, j = best_pair
    if not (totals[:i].sum() and totals[i:j].sum() and totals[j:].sum()):
        raise ValueError(f"The chosen days {best_pair} leave a split empty.")
    return best_pair


def find_boundaries(parquet_path: str | Path) -> Boundaries:
    """Compute the split from the timestamp column alone. No labels are read."""
    timestamps = (
        pl.scan_parquet(refuse_li(parquet_path)).select("timestamp").collect().to_series()
    )
    microseconds = timestamps.cast(pl.Int64)
    days = ((microseconds - microseconds.min()) // MICROSECONDS_PER_DAY).to_numpy()
    daily = np.bincount(days).tolist()
    t1_day, t2_day = choose_split_days(daily)
    return Boundaries(timestamps.min(), daily, t1_day, t2_day)


def split_predicates(t1: datetime, t2: datetime) -> dict[str, pl.Expr]:
    timestamp = pl.col("timestamp")
    return {
        "train": timestamp < t1,
        "validation": (timestamp >= t1) & (timestamp < t2),
        "test": timestamp >= t2,
    }


def count_per_split(frame: pl.LazyFrame, t1: datetime, t2: datetime) -> dict[str, dict]:
    """Rows and laundering transactions in each split of the given frame."""
    expressions = []
    for name, predicate in split_predicates(t1, t2).items():
        expressions.append(predicate.sum().alias(f"{name}_rows"))
        expressions.append((predicate & pl.col("is_laundering")).sum().alias(f"{name}_laundering"))
    counts = frame.select(expressions).collect().row(0, named=True)
    return {
        name: {"rows": counts[f"{name}_rows"], "laundering": counts[f"{name}_laundering"]}
        for name in SPLITS
    }


def check_input(raw_path: str | Path, load_report: str | Path, rows: int) -> dict[str, str]:
    """Confirm that the CSV and row count are the ones recorded when the data was loaded."""
    raw_path = refuse_li(raw_path)
    loaded = json.loads(Path(load_report).read_text(encoding="utf-8"))
    sha256 = sha256_file(raw_path)
    if sha256 != loaded["input_sha256"]:
        raise ValueError("The raw CSV differs from the one in the load report.")
    if rows != loaded["rows"]:
        raise ValueError("The Parquet row count differs from the load report.")
    return {"file": raw_path.name, "sha256": sha256}


def split_document(
    boundaries: Boundaries, counts: dict[str, dict], input_file: dict[str, str]
) -> dict:
    """The contents of ``splits/split_v1.json``, apart from the run measurements."""
    rows = sum(boundaries.daily_transactions)
    day_ranges = {
        "train": (0, boundaries.t1_day - 1),
        "validation": (boundaries.t1_day, boundaries.t2_day - 1),
        "test": (boundaries.t2_day, len(boundaries.daily_transactions) - 1),
    }
    return {
        "version": "split_v1",
        "method": {
            "description": (
                "Whole 24-hour windows from the earliest transaction. Every pair of days "
                "i < j is scored by max(|share - target| / target) over the three splits' "
                "transaction shares; the lowest score wins, ties going to the smallest "
                "(i, j). Labels are not used to choose the split."
            ),
            "target_shares": list(TARGET_SHARES),
            "reference": REFERENCE,
            "reference_licence": "Apache-2.0",
        },
        "input": input_file,
        "anchor": boundaries.anchor.isoformat(),
        "t1_day": boundaries.t1_day,
        "t2_day": boundaries.t2_day,
        "t1": boundaries.t1.isoformat(),
        "t2": boundaries.t2.isoformat(),
        "boundary_rule": "train: timestamp < t1; validation: t1 <= timestamp < t2; "
        "test: timestamp >= t2",
        "daily_transactions": boundaries.daily_transactions,
        "splits": {
            name: {
                "first_day": day_ranges[name][0],
                "last_day": day_ranges[name][1],
                "rows": counts[name]["rows"],
                "share_of_rows": round(counts[name]["rows"] / rows, 6),
                "laundering": counts[name]["laundering"],
            }
            for name in SPLITS
        },
        "totals": {
            "rows": rows,
            "laundering": sum(counts[name]["laundering"] for name in SPLITS),
        },
        "history": {
            "rule": "A transaction's features may use only transactions at or before its time.",
            "train": "Earlier train-period transactions.",
            "validation": "Train-period and earlier validation-period transactions.",
            "test": "Train, validation and earlier test-period transactions.",
            "difference_from_reference": (
                "The reference graphs hold every edge up to the end of the split's period "
                "(all edges for test), including edges later than the one being scored. "
                "The rule above is stricter."
            ),
        },
    }


def build_split(parquet_path: str | Path, raw_path: str | Path, load_report: str | Path) -> dict:
    """Boundaries and per-split counts. Reads test labels, only to count them."""
    check_split("test")
    start = time.perf_counter()
    parquet_path = refuse_li(parquet_path)
    boundaries = find_boundaries(parquet_path)
    input_file = check_input(raw_path, load_report, sum(boundaries.daily_transactions))
    counts = count_per_split(pl.scan_parquet(parquet_path), boundaries.t1, boundaries.t2)
    document = split_document(boundaries, counts, input_file)
    document["run"] = {
        "seconds": round(time.perf_counter() - start, 2),
        "peak_memory_mb": peak_memory_mb(),
    }
    return document


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--parquet", default="data/interim/hi_small.parquet")
    parser.add_argument("--raw", default="data/raw/HI-Small_Trans.csv")
    parser.add_argument("--load-report", default="reports/week9_load.json")
    parser.add_argument("--output", default="splits/split_v1.json")
    args = parser.parse_args(argv)

    if Path(args.output).exists():
        raise SystemExit(f"{args.output} already exists. The counting command runs only once.")
    result = build_split(args.parquet, args.raw, args.load_report)
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
