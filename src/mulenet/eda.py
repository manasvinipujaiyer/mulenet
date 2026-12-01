"""Aggregate statistics for HI-Small, written to ``reports/week9_eda.json``.

Statistics without labels cover every day. Statistics that use labels cover train
and validation only. Full-data laundering totals are copied from the split file.

Run from the repository root: ``uv run python -m mulenet.eda``
"""

import argparse
import json
import time
from pathlib import Path

import polars as pl

from mulenet.data import PARQUET_PATH, SPLIT_PATH, load_split, scan_unlabelled
from mulenet.runtime import peak_memory_mb, write_json

AMOUNT_QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
ACCOUNT_QUANTILES = (0.25, 0.5, 0.75, 0.9, 0.99, 0.999)
# Smaller groups get no quantiles, which would come close to listing single rows.
MIN_GROUP_FOR_QUANTILES = 20
PAPER_HI_SMALL = {
    "source": "arXiv:2306.16424v3, Appendix A, Table 4",
    "days": 10,
    "bank_accounts": "515K",
    "transactions": "5M",
    "laundering_transactions": "3.6K",
    "laundering_rate_one_per": 981,
}


def quantile_columns(column: str, quantiles: tuple[float, ...]) -> list[pl.Expr]:
    return [pl.col(column).quantile(q, "linear").alias(f"p{q * 100:g}") for q in quantiles]


def rate(transactions: int, laundering: int) -> dict:
    return {
        "transactions": transactions,
        "laundering": laundering,
        "laundering_rate": laundering / transactions if transactions else None,
        "one_in": round(transactions / laundering, 1) if laundering else None,
    }


def counts_by(frame: pl.LazyFrame, column: str) -> dict[str, int]:
    """Transactions per value of a column, largest first."""
    table = (
        frame.group_by(pl.col(column).cast(pl.String))
        .len()
        .sort(["len", column], descending=[True, False])
        .collect()
    )
    return dict(table.iter_rows())


def rates_by(frame: pl.LazyFrame, column: str) -> dict[str, dict]:
    """Transactions and laundering rate per value of a column, largest first."""
    table = (
        frame.group_by(pl.col(column).cast(pl.String))
        .agg(pl.len().alias("transactions"), pl.col("is_laundering").sum().alias("laundering"))
        .sort(["transactions", column], descending=[True, False])
        .collect()
    )
    return {name: rate(count, laundering) for name, count, laundering in table.iter_rows()}


def spread(per_account: pl.DataFrame) -> dict:
    """Distribution of a ``len`` column holding one transaction count per account."""
    row = per_account.select(
        pl.len().alias("accounts"),
        *quantile_columns("len", ACCOUNT_QUANTILES),
        pl.col("len").mean().alias("mean"),
        pl.col("len").max().alias("max"),
    ).row(0, named=True)
    row["mean"] = round(row["mean"], 3)
    return row


def describe_all_days(frame: pl.LazyFrame) -> dict:
    """Statistics over every transaction. The frame carries no labels."""
    differs = pl.col("payment_currency").cast(pl.String) != pl.col("receiving_currency").cast(
        pl.String
    )
    is_self = pl.col("from_account_key") == pl.col("to_account_key")
    totals = (
        frame.select(
            pl.len().alias("transactions"),
            pl.col("timestamp").min().alias("first"),
            pl.col("timestamp").max().alias("last"),
            differs.sum().alias("differs"),
            is_self.sum().alias("self"),
        )
        .collect()
        .row(0, named=True)
    )
    transactions = totals["transactions"]
    by_date = (
        frame.group_by(pl.col("timestamp").dt.date().alias("date")).len().sort("date").collect()
    )

    sender = frame.select(pl.col("from_account_key").alias("account"))
    receiver = frame.select(pl.col("to_account_key").alias("account"))
    other_receiver = frame.filter(~is_self).select(pl.col("to_account_key").alias("account"))
    involving = pl.concat([sender, other_receiver]).group_by("account").len().collect()

    return {
        "transactions": transactions,
        "distinct_accounts": involving.height,
        "first_timestamp": totals["first"].isoformat(),
        "last_timestamp": totals["last"].isoformat(),
        "calendar_days_with_transactions": by_date.height,
        "transactions_by_date": {date.isoformat(): count for date, count in by_date.iter_rows()},
        "counts_by_payment_format": counts_by(frame, "payment_format"),
        "counts_by_payment_currency": counts_by(frame, "payment_currency"),
        "counts_by_receiving_currency": counts_by(frame, "receiving_currency"),
        "payment_and_receiving_currency_differ": {
            "transactions": totals["differs"],
            "share": totals["differs"] / transactions,
        },
        "self_transfers": {
            "definition": "Sender and receiver have the same bank and account ID.",
            "transactions": totals["self"],
            "share": totals["self"] / transactions,
        },
        "transactions_per_account": {
            "definition": "A self-transfer counts once. 'sent' and 'received' cover only "
            "accounts with at least one such transaction.",
            "involving": spread(involving),
            "sent": spread(sender.group_by("account").len().collect()),
            "received": spread(receiver.group_by("account").len().collect()),
        },
    }


def amount_quantiles(frame: pl.LazyFrame, by: list[str], min_group: int) -> list[dict]:
    table = (
        frame.group_by([*by, "is_laundering"])
        .agg(pl.len().alias("transactions"), *quantile_columns("amount_paid", AMOUNT_QUANTILES))
        .with_columns(pl.col(name).cast(pl.String) for name in by)
        .sort([*by, "is_laundering"])
        .collect()
    )
    rows = []
    for row in table.iter_rows(named=True):
        group = {name: row.pop(name) for name in by}
        label = "laundering" if row.pop("is_laundering") else "normal"
        count = row.pop("transactions")
        rows.append(
            {
                **group,
                "label": label,
                "transactions": count,
                "quantiles": row if count >= min_group else None,
            }
        )
    return rows


def build_eda(
    parquet_path: str | Path = PARQUET_PATH,
    split_path: str | Path = SPLIT_PATH,
    min_group: int = MIN_GROUP_FOR_QUANTILES,
) -> dict:
    start = time.perf_counter()
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    all_days = describe_all_days(scan_unlabelled(parquet_path))
    if all_days["transactions"] != split["totals"]["rows"]:
        raise ValueError("The Parquet row count differs from the split file.")

    frames = {
        name: load_split(name, parquet_path, split_path) for name in ("train", "validation")
    }
    per_split = {}
    for name, frame in frames.items():
        row = (
            frame.select(pl.len().alias("rows"), pl.col("is_laundering").sum().alias("laundering"))
            .collect()
            .row(0, named=True)
        )
        recorded = split["splits"][name]
        if (row["rows"], row["laundering"]) != (recorded["rows"], recorded["laundering"]):
            raise ValueError(f"The {name} counts differ from the split file.")
        per_split[name] = rate(row["rows"], row["laundering"])

    labelled = pl.concat(frames.values())
    combined = rate(
        sum(part["transactions"] for part in per_split.values()),
        sum(part["laundering"] for part in per_split.values()),
    )
    full = rate(split["totals"]["rows"], split["totals"]["laundering"])
    first_ten_days = list(all_days["transactions_by_date"].values())[:10]

    return {
        "scope": {
            "all_days": "No labels are used.",
            "train_and_validation": "Uses labels, for transactions before t2 only.",
            "full_data_laundering": "Copied from the one-time counting run in the split file.",
            "t1": split["t1"],
            "t2": split["t2"],
        },
        "all_days": all_days,
        "train_and_validation": {
            "totals": {**per_split, "combined": combined},
            "by_payment_format": rates_by(labelled, "payment_format"),
            "by_payment_currency": rates_by(labelled, "payment_currency"),
            "by_receiving_currency": rates_by(labelled, "receiving_currency"),
            "amount_paid": {
                "note": "The overall figures mix currencies without conversion. Groups under "
                f"{min_group} transactions have no quantiles.",
                "all_currencies": amount_quantiles(labelled, [], min_group),
                "by_payment_currency": amount_quantiles(
                    labelled, ["payment_currency"], min_group
                ),
            },
        },
        "full_data_laundering": full,
        "paper_comparison": {
            "paper": PAPER_HI_SMALL,
            "this_data": {
                "calendar_days_with_transactions": all_days["calendar_days_with_transactions"],
                "transactions_on_first_10_dates": sum(first_ten_days),
                "distinct_accounts": all_days["distinct_accounts"],
                "transactions": full["transactions"],
                "laundering_transactions": full["laundering"],
                "laundering_rate_one_per": full["one_in"],
            },
            "paper_internal_mismatch": {
                "note": "The paper's laundering count and rate do not agree with each other.",
                "rate_implied_by_rounded_paper_counts_one_per": round(5_000_000 / 3_600),
                "laundering_count_implied_by_paper_rate_and_our_rows": round(
                    full["transactions"] / PAPER_HI_SMALL["laundering_rate_one_per"]
                ),
            },
        },
        "run": {
            "seconds": round(time.perf_counter() - start, 2),
            "peak_memory_mb": peak_memory_mb(),
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--parquet", default=PARQUET_PATH)
    parser.add_argument("--split", default=SPLIT_PATH)
    parser.add_argument("--output", default="reports/week9_eda.json")
    args = parser.parse_args(argv)

    report = build_eda(args.parquet, args.split)
    write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
