"""Convert the raw HI-Small transactions CSV to a time-ordered Parquet file.

Run from the repository root: ``uv run python -m mulenet.convert``
"""

import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path

import polars as pl

from mulenet.guards import refuse_li
from mulenet.runtime import peak_memory_mb, sha256_file, write_json

# The raw header repeats the name "Account", so columns are renamed by position.
RAW_HEADER = [
    "Timestamp",
    "From Bank",
    "Account",
    "To Bank",
    "Account",
    "Amount Received",
    "Receiving Currency",
    "Amount Paid",
    "Payment Currency",
    "Payment Format",
    "Is Laundering",
]

# Bank and account IDs stay as text: bank IDs have leading zeros.
RAW_SCHEMA = {
    "timestamp": pl.String,
    "from_bank": pl.String,
    "from_account": pl.String,
    "to_bank": pl.String,
    "to_account": pl.String,
    "amount_received": pl.Float64,
    "receiving_currency": pl.Categorical,
    "amount_paid": pl.Float64,
    "payment_currency": pl.Categorical,
    "payment_format": pl.Categorical,
    "is_laundering": pl.String,
}

OUTPUT_COLUMNS = [
    "tx_index",
    "timestamp",
    "from_bank",
    "from_account",
    "from_account_key",
    "to_bank",
    "to_account",
    "to_account_key",
    "amount_received",
    "receiving_currency",
    "amount_paid",
    "payment_currency",
    "payment_format",
    "is_laundering",
    "csv_row",
]

TIMESTAMP_FORMAT = "%Y/%m/%d %H:%M"
KEY_SEPARATOR = ":"
MEMORY_LIMIT_MB = 4096


def account_key(bank: str, account: str) -> pl.Expr:
    """An account ID is only identified together with its bank."""
    return pl.concat_str([pl.col(bank), pl.col(account)], separator=KEY_SEPARATOR)


def check_header(path: Path) -> None:
    with open(path, newline="", encoding="utf-8-sig") as handle:
        header = next(csv.reader(handle), None)
    if header != RAW_HEADER:
        raise ValueError(f"Unexpected CSV header in {path.name}: {header}")


def scan_raw(path: str | os.PathLike[str]) -> pl.LazyFrame:
    """Lazy, typed view of the raw CSV, ordered by timestamp and then CSV order.

    ``csv_row`` is the 0-based data row in the CSV. ``tx_index`` is the 0-based
    position after sorting by ``(timestamp, csv_row)``.
    """
    path = refuse_li(path)
    check_header(path)
    return (
        pl.scan_csv(
            path,
            has_header=False,
            skip_rows=1,
            schema=RAW_SCHEMA,
            row_index_name="csv_row",
        )
        .with_columns(
            pl.col("timestamp").str.to_datetime(TIMESTAMP_FORMAT, time_unit="us"),
            # Raises on any label other than "0" or "1".
            pl.col("is_laundering").replace_strict(
                {"0": False, "1": True}, return_dtype=pl.Boolean
            ),
            account_key("from_bank", "from_account").alias("from_account_key"),
            account_key("to_bank", "to_account").alias("to_account_key"),
        )
        .sort("timestamp", "csv_row")
        .with_row_index("tx_index")
        .select(OUTPUT_COLUMNS)
    )


def verify(path: Path) -> int:
    """Check the written file and return its row count."""
    frame = pl.scan_parquet(path)

    nulls = frame.null_count().collect().row(0, named=True)
    if any(nulls.values()):
        raise ValueError(f"Missing values: { {k: v for k, v in nulls.items() if v} }")

    id_columns = ["from_bank", "from_account", "to_bank", "to_account"]
    has_separator = pl.any_horizontal(
        pl.col(column).str.contains(KEY_SEPARATOR, literal=True) for column in id_columns
    )
    if frame.select(has_separator.sum()).collect().item():
        raise ValueError(f"A bank or account ID contains {KEY_SEPARATOR!r}.")

    order = pl.read_parquet(path, columns=["tx_index", "timestamp", "csv_row"])
    if order.height == 0:
        raise ValueError("No transactions were read.")
    expected_index = pl.int_range(0, order.height, dtype=pl.UInt32, eager=True)
    if not (order["tx_index"] == expected_index).all():
        raise ValueError("tx_index does not match the row order.")
    later_time = pl.col("timestamp") > pl.col("timestamp").shift(1)
    same_time = pl.col("timestamp") == pl.col("timestamp").shift(1)
    later_row = pl.col("csv_row") > pl.col("csv_row").shift(1)
    in_order = order.select((later_time | (same_time & later_row)).slice(1).all()).item()
    if not in_order:
        raise ValueError("Rows are not ordered by (timestamp, csv_row).")
    return order.height


def account_summary(path: Path) -> dict[str, int]:
    """Counts showing whether account and bank IDs are unique on their own. Uses no labels."""
    frame = pl.scan_parquet(path)
    sides = [
        frame.select(
            pl.col(f"{side}_bank").alias("bank"), pl.col(f"{side}_account").alias("account")
        )
        for side in ("from", "to")
    ]
    pairs = pl.concat(sides).unique().collect()
    banks_per_account = pairs.group_by("account").len()
    banks = pairs["bank"].unique()
    return {
        "distinct_account_ids": banks_per_account.height,
        "distinct_bank_account_pairs": pairs.height,
        "account_ids_at_more_than_one_bank": banks_per_account.filter(pl.col("len") > 1).height,
        "max_banks_for_one_account_id": banks_per_account["len"].max(),
        "distinct_bank_ids": banks.len(),
        "distinct_bank_ids_ignoring_leading_zeros": banks.str.strip_chars_start("0").n_unique(),
    }


def convert(input_path: str | os.PathLike[str], output_path: str | os.PathLike[str]) -> dict:
    """Write the Parquet file and return an aggregate report of the run."""
    start = time.perf_counter()
    input_path = refuse_li(input_path)
    output_path = refuse_li(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Write beside the target, so a failed run never leaves a bad output file.
    partial = output_path.with_name(output_path.name + ".tmp")
    try:
        scan_raw(input_path).sink_parquet(partial)
        rows = verify(partial)
        os.replace(partial, output_path)
    finally:
        partial.unlink(missing_ok=True)
    conversion_seconds = time.perf_counter() - start
    conversion_peak_mb = peak_memory_mb()

    accounts = account_summary(output_path)
    schema = pl.scan_parquet(output_path).collect_schema()

    return {
        "input_file": input_path.name,
        "input_size_bytes": input_path.stat().st_size,
        "input_sha256": sha256_file(input_path),
        "output_file": output_path.name,
        "output_size_bytes": output_path.stat().st_size,
        "rows": rows,
        "schema": {name: str(dtype) for name, dtype in schema.items()},
        "order": "timestamp, then CSV order",
        "accounts": accounts,
        "conversion_seconds": round(conversion_seconds, 2),
        "total_seconds": round(time.perf_counter() - start, 2),
        # Peaks are the process high-water mark at that point in the run.
        "conversion_peak_memory_mb": conversion_peak_mb,
        "peak_memory_mb": peak_memory_mb(),
        "environment": {
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "polars": pl.__version__,
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", default="data/raw/HI-Small_Trans.csv")
    parser.add_argument("--output", default="data/interim/hi_small.parquet")
    parser.add_argument("--report", default="reports/week9_load.json")
    args = parser.parse_args(argv)

    report = convert(args.input, args.output)
    write_json(args.report, report)
    print(json.dumps(report, indent=2))
    if report["peak_memory_mb"] > MEMORY_LIMIT_MB:
        print(f"WARNING: peak memory is above {MEMORY_LIMIT_MB} MB. Stop and report this.")


if __name__ == "__main__":
    main()
