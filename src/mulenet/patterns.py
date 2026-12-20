"""Match the laundering attempts in the patterns file to train and validation transactions.

Rows at or after t2 are dropped while the file is read, and nothing about them is
reported. An attempt that also has earlier rows is marked cut off in the membership
table only, never counted in the report. The test run reads the file with
``include_test``, which keeps those rows, so no attempt is cut off there.

Run from the repository root: ``uv run python -m mulenet.patterns``
"""

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import polars as pl

from mulenet.convert import TIMESTAMP_FORMAT
from mulenet.data import PARQUET_PATH, SPLIT_PATH, load_split, read_boundaries
from mulenet.guards import check_split, refuse_li
from mulenet.runtime import peak_memory_mb, sha256_file, write_json

BEGIN = "BEGIN LAUNDERING ATTEMPT - "
END = "END LAUNDERING ATTEMPT - "
# A pattern row has the CSV's columns, in the CSV's order, ending with the label.
MATCH_COLUMNS = [
    "timestamp",
    "from_bank",
    "from_account",
    "to_bank",
    "to_account",
    "amount_received",
    "receiving_currency",
    "amount_paid",
    "payment_currency",
    "payment_format",
]
AMOUNT_COLUMNS = ("amount_received", "amount_paid")
CURRENCY_COLUMNS = ("receiving_currency", "payment_currency", "payment_format")
PATTERN_SCHEMA = {
    "row_id": pl.UInt32,
    "attempt_id": pl.UInt32,
    "pattern_type": pl.String,
    "attempt_cut_off": pl.Boolean,
    **{name: pl.String for name in MATCH_COLUMNS},
    "timestamp": pl.Datetime("us"),
    **{name: pl.Float64 for name in AMOUNT_COLUMNS},
}


def pattern_type(text: str) -> str:
    """The type is the text before the colon, as in ``FAN-OUT:  Max 16-degree Fan-Out``."""
    return text.split(":", 1)[0].strip()


# Errors name a line number only, so a message can never show a row's contents.
def parse_time(line: str, number: int) -> datetime:
    try:
        return datetime.strptime(line.split(",", 1)[0], TIMESTAMP_FORMAT)
    except ValueError:
        raise ValueError(f"Line {number}: unreadable timestamp.") from None


def parse_row(line: str, number: int) -> dict:
    fields = next(csv.reader([line]))
    if len(fields) != len(MATCH_COLUMNS) + 1 or fields[-1] != "1":
        raise ValueError(f"Line {number}: expected a laundering row with 11 fields.")
    row = dict(zip(MATCH_COLUMNS, fields[:-1], strict=True))
    row["timestamp"] = parse_time(line, number)
    try:
        for name in AMOUNT_COLUMNS:
            row[name] = float(row[name])
    except ValueError:
        raise ValueError(f"Line {number}: unreadable amount.") from None
    return row


def parse_patterns(path: str | Path, t2: datetime, include_test: bool = False) -> pl.DataFrame:
    """One row per pattern transaction before t2, or all of them with ``include_test``.

    Attempts are numbered from 0 in file order, counting only those with at least
    one kept row. ``include_test`` keeps rows at or after t2 as well, and is refused
    unless the test split is open. Only the test run uses it.
    """
    if include_test:
        check_split("test")
    rows: list[dict] = []
    attempts = 0
    current = None
    kept: list[dict] = []
    cut_off = False
    with open(refuse_li(path), encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            if line.startswith(BEGIN):
                if current is not None:
                    raise ValueError(f"Line {number}: an attempt starts inside another.")
                current, kept, cut_off = pattern_type(line.removeprefix(BEGIN)), [], False
            elif line.startswith(END):
                if current is None or pattern_type(line.removeprefix(END)) != current:
                    raise ValueError(f"Line {number}: this END does not match a BEGIN.")
                if kept:
                    for row in kept:
                        rows.append(
                            {
                                "row_id": len(rows),
                                "attempt_id": attempts,
                                "pattern_type": current,
                                "attempt_cut_off": cut_off,
                                **row,
                            }
                        )
                    attempts += 1
                current = None
            elif current is None:
                raise ValueError(f"Line {number}: text outside an attempt.")
            elif parse_time(line, number) >= t2 and not include_test:
                cut_off = True
            else:
                kept.append(parse_row(line, number))
    if current is not None:
        raise ValueError("The file ends inside an attempt.")
    return pl.DataFrame(rows, schema=PATTERN_SCHEMA)


def candidate_matches(pattern: pl.DataFrame, transactions: pl.LazyFrame) -> pl.DataFrame:
    """Every (pattern row, transaction) pair that agrees on all the match columns."""
    return (
        transactions.join(
            pattern.lazy().select("row_id", *MATCH_COLUMNS), on=MATCH_COLUMNS, how="inner"
        )
        .select("row_id", "tx_index", "is_laundering")
        .collect()
    )


def without_leading_zeros(frame):
    return frame.with_columns(pl.col("from_bank", "to_bank").str.strip_chars_start("0"))


def attempts_by_type(pattern: pl.DataFrame, exact: pl.DataFrame, t1: datetime) -> dict:
    per_attempt = pattern.group_by("attempt_id", "pattern_type").agg(
        (pl.col("timestamp") < t1).any().alias("in_train"),
        (pl.col("timestamp") >= t1).any().alias("in_validation"),
        pl.len().alias("transactions"),
    )
    in_train, in_validation = pl.col("in_train"), pl.col("in_validation")
    by_type = (
        per_attempt.group_by("pattern_type")
        .agg(
            pl.len().alias("attempts"),
            (in_train & ~in_validation).sum().alias("train_only"),
            (~in_train & in_validation).sum().alias("validation_only"),
            (in_train & in_validation).sum().alias("train_and_validation"),
            pl.col("transactions").sum(),
        )
        .sort("pattern_type")
    )
    matched = dict(
        pattern.join(exact, on="row_id", how="semi").group_by("pattern_type").len().iter_rows()
    )
    result = {}
    for row in by_type.iter_rows(named=True):
        name = row.pop("pattern_type")
        result[name] = {**row, "matched_exactly": matched.get(name, 0)}
    return result


def coverage(laundering: pl.DataFrame, membership: pl.DataFrame) -> dict:
    """How many of the given laundering transactions belong to no pattern."""
    outside = laundering.join(membership, on="tx_index", how="anti").height
    return {
        "laundering": laundering.height,
        "in_a_pattern": laundering.height - outside,
        "in_no_pattern": outside,
        "share_in_no_pattern": outside / laundering.height if laundering.height else None,
    }


def build_patterns(
    patterns_path: str | Path,
    parquet_path: str | Path = PARQUET_PATH,
    split_path: str | Path = SPLIT_PATH,
) -> tuple[dict, pl.DataFrame]:
    """Return the aggregate report and the pattern membership table."""
    start = time.perf_counter()
    patterns_path = refuse_li(patterns_path)
    t1, t2 = read_boundaries(split_path)
    pattern = parse_patterns(patterns_path, t2)

    frames = {name: load_split(name, parquet_path, split_path) for name in ("train", "validation")}
    transactions = (
        pl.concat(frames.values())
        .select("tx_index", *MATCH_COLUMNS, "is_laundering")
        .with_columns(pl.col(*CURRENCY_COLUMNS).cast(pl.String))
    )

    matches = candidate_matches(pattern, transactions)
    candidates = matches.group_by("row_id").len()
    exact = candidates.filter(pl.col("len") == 1).select("row_id")
    ambiguous = candidates.height - exact.height
    unmatched = pattern.join(candidates, on="row_id", how="anti")
    relaxed = 0
    if unmatched.height:
        relaxed = candidate_matches(
            without_leading_zeros(unmatched), without_leading_zeros(transactions)
        )["row_id"].n_unique()

    exact_matches = matches.join(exact, on="row_id", how="semi")
    membership = (
        exact_matches.join(pattern, on="row_id", how="inner")
        .select("tx_index", "attempt_id", "pattern_type", "attempt_cut_off")
        .unique()
        .sort("tx_index", "attempt_id")
    )
    repeated = membership.group_by("tx_index").len().filter(pl.col("len") > 1).height

    laundering = {
        name: frame.filter(pl.col("is_laundering")).select("tx_index").collect()
        for name, frame in frames.items()
    }
    laundering["combined"] = pl.concat(laundering.values())

    report = {
        "scope": "Train and validation only. Pattern rows at or after t2 are not described.",
        "input": {"file": patterns_path.name, "sha256": sha256_file(patterns_path)},
        "t1": t1.isoformat(),
        "t2": t2.isoformat(),
        "attempts": {
            "with_rows_before_t2": pattern["attempt_id"].n_unique(),
            "by_pattern_type": attempts_by_type(pattern, exact, t1),
        },
        "matching": {
            "matched_on": MATCH_COLUMNS,
            "pattern_transactions": pattern.height,
            "matched_exactly": exact.height,
            "share_matched_exactly": exact.height / pattern.height if pattern.height else None,
            "ambiguous": ambiguous,
            "unmatched": unmatched.height,
            "unmatched_that_match_ignoring_bank_leading_zeros": relaxed,
            "pattern_rows_sharing_a_transaction": exact.height
            - exact_matches["tx_index"].n_unique(),
            "transactions_in_more_than_one_attempt": repeated,
            "matched_but_not_labelled_laundering": exact_matches.filter(~pl.col("is_laundering"))[
                "tx_index"
            ].n_unique(),
        },
        "laundering_by_pattern_membership": {
            name: coverage(frame, membership) for name, frame in laundering.items()
        },
        "membership_rows": membership.height,
        "run": {
            "seconds": round(time.perf_counter() - start, 2),
            "peak_memory_mb": peak_memory_mb(),
        },
    }
    return report, membership


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--patterns", default="data/raw/HI-Small_Patterns.txt")
    parser.add_argument("--parquet", default=PARQUET_PATH)
    parser.add_argument("--split", default=SPLIT_PATH)
    parser.add_argument("--membership", default="data/interim/pattern_membership.parquet")
    parser.add_argument("--output", default="reports/week9_patterns.json")
    args = parser.parse_args(argv)

    report, membership = build_patterns(args.patterns, args.parquet, args.split)
    membership_path = refuse_li(args.membership)
    membership_path.parent.mkdir(parents=True, exist_ok=True)
    membership.write_parquet(membership_path)
    write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
