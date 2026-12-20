"""Evidence packs: one JSON file per alert, built from the transaction data alone.

A pack holds the alert, its seven feature values, the transactions of the sender and the receiver
around it, and simple counts. It holds no label and no true pattern. Building the packs never reads
the label column or the pattern file: ``load_history``, ``build_pack`` and ``build_packs`` work
on ``scan_history`` rows, which have no label, and this module imports no pattern code. The
command ``run`` first refits the model (``scoring``), which reads train labels to fit it and no
other label. Validation labels and patterns belong to ``answer_key``.

Rules (documented in ``docs/alertpilot.md``):

- The window is 24 hours before to 24 hours after the alert, and only rows with timestamp < t2.
- Context rows are the account's transactions as sender or receiver, the alert excluded. Up to
  ``CAP_PER_SIDE`` rows before the alert and as many after, each side nearest in time first.
  What was left out is recorded per side.
- Counts cover the whole window, not only the context rows. Self-transfers are left out of the
  counterparties and of the in and out totals, and are counted and totalled on their own.

Validation only. Run from the repository root: ``uv run python -m mulenet.alertpilot.packs``
"""

import argparse
import math
import statistics
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from mulenet.alertpilot.schema import SCHEMA_VERSION, validate_pack
from mulenet.alertpilot.scoring import (
    FEATURES_DIR,
    MODEL_PATH,
    RESULTS_PATH,
    HashMismatch,
    score_validation,
)
from mulenet.data import PARQUET_PATH, SPLIT_PATH, read_boundaries, scan_history
from mulenet.model import KEPT_FEATURES
from mulenet.runtime import peak_memory_mb, write_json

WINDOW_HOURS = 24
CAP_PER_SIDE = 25
PACKS_DIR = "data/alertpilot/packs_validation"
REPORT_PATH = "reports/week15_packs.json"
MEMORY_LIMIT_MIB = 4096
UNITS = 1_000_000  # Amounts are summed in whole millionths, as the v1 features do.
FIELDS = [
    "tx_index",
    "timestamp",
    "from_account_key",
    "to_account_key",
    "amount_paid",
    "payment_currency",
    "amount_received",
    "receiving_currency",
    "payment_format",
]


def minutes_between(later: datetime, earlier: datetime) -> int | float:
    """Signed minutes from ``earlier`` to ``later``, a whole number when it is one."""
    minutes = (later - earlier).total_seconds() / 60
    return int(minutes) if minutes == int(minutes) else minutes


def transaction(row: dict) -> dict:
    """The fields shared by an alert and a context row."""
    return {
        "tx_index": int(row["tx_index"]),
        "timestamp": row["timestamp"].isoformat(),
        "sender_key": row["from_account_key"],
        "receiver_key": row["to_account_key"],
        "amount_paid": float(row["amount_paid"]),
        "payment_currency": str(row["payment_currency"]),
        "amount_received": float(row["amount_received"]),
        "receiving_currency": str(row["receiving_currency"]),
        "payment_format": str(row["payment_format"]),
        "is_self_transfer": row["from_account_key"] == row["to_account_key"],
    }


def totals(frame: pl.DataFrame, amount: str, currency: str) -> dict[str, float]:
    """Sum of ``amount`` per ``currency``, in whole millionths, sorted by currency."""
    if frame.is_empty():
        return {}
    grouped = (
        frame.select(
            pl.col(currency).cast(pl.String),
            (pl.col(amount) * UNITS).round().cast(pl.Int64).alias("units"),
        )
        .group_by(currency)
        .agg(pl.col("units").sum())
        .sort(currency)
    )
    return {row[currency]: row["units"] / UNITS for row in grouped.iter_rows(named=True)}


def counts(window: pl.DataFrame, key: str) -> dict:
    """Counterparties and totals over the whole window. Self-transfers are kept apart."""
    sender, receiver = pl.col("from_account_key"), pl.col("to_account_key")
    own = window.filter((sender == key) & (receiver == key))
    others = window.filter(sender != receiver)
    incoming = others.filter(receiver == key)
    outgoing = others.filter(sender == key)
    return {
        "distinct_counterparties_in": incoming["from_account_key"].n_unique(),
        "distinct_counterparties_out": outgoing["to_account_key"].n_unique(),
        "total_in_by_currency": totals(incoming, "amount_received", "receiving_currency"),
        "total_out_by_currency": totals(outgoing, "amount_paid", "payment_currency"),
        "self_transfers": {
            "count": own.height,
            "total_by_currency": totals(own, "amount_paid", "payment_currency"),
        },
    }


def context_rows(frame: pl.DataFrame, key: str, alert_time: datetime) -> list[dict]:
    rows = []
    for row in frame.iter_rows(named=True):
        rows.append(
            {
                **transaction(row),
                "minutes_from_alert": minutes_between(row["timestamp"], alert_time),
                "account_role": (
                    "both"
                    if row["from_account_key"] == row["to_account_key"]
                    else "sender"
                    if row["from_account_key"] == key
                    else "receiver"
                ),
            }
        )
    return rows


def account_section(
    history: pl.DataFrame, key: str, role: str, alert: dict, t2: datetime, cap: int
) -> dict:
    """One account's window, context rows (capped per side), what was left out, and counts."""
    time_of, index = alert["timestamp"], alert["tx_index"]
    start = time_of - timedelta(hours=WINDOW_HOURS)
    end = time_of + timedelta(hours=WINDOW_HOURS)
    stamp = pl.col("timestamp")
    window = history.filter(
        ((pl.col("from_account_key") == key) | (pl.col("to_account_key") == key))
        & (stamp >= start)
        & (stamp <= end)
        & (stamp < t2)
        & (pl.col("tx_index") != index)
    )
    before = window.filter((stamp < time_of) | ((stamp == time_of) & (pl.col("tx_index") < index)))
    after = window.filter((stamp > time_of) | ((stamp == time_of) & (pl.col("tx_index") > index)))
    # Nearest the alert first on each side; equal times are ordered by tx_index.
    near_before = before.sort(["timestamp", "tx_index"], descending=[True, True]).head(cap)
    near_after = after.sort(["timestamp", "tx_index"]).head(cap)
    return {
        "account_key": key,
        "role_in_alert": role,
        "window": {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "cut_at_t2": end >= t2,
            "transactions": window.height,
        },
        "context": {
            "before": context_rows(near_before, key, time_of),
            "after": context_rows(near_after, key, time_of),
        },
        "left_out": {
            "before": before.height - near_before.height,
            "after": after.height - near_after.height,
        },
        "counts": counts(window, key),
    }


def build_pack(
    alert: dict, history: pl.DataFrame, t2: datetime, model_sha256: str, cap: int = CAP_PER_SIDE
) -> dict:
    """The evidence pack of one alert. ``history`` holds unlabelled transactions only."""
    sections = [
        account_section(history, alert["from_account_key"], "sender", alert, t2, cap),
        account_section(history, alert["to_account_key"], "receiver", alert, t2, cap),
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "split": "validation",
        "rules": {
            "window_hours": WINDOW_HOURS,
            "cap_per_side": cap,
            "t2": t2.isoformat(),
            "model_sha256": model_sha256,
        },
        "alert": {
            **transaction(alert),
            "day": alert["day"].isoformat(),
            "score": float(alert["score"]),
            "rank": int(alert["rank"]),
            "features": {
                name: None if alert[name] is None or math.isnan(alert[name]) else float(alert[name])
                for name in KEPT_FEATURES
            },
        },
        "accounts": sections,
    }


def build_packs(
    alerts: pl.DataFrame,
    history: pl.DataFrame,
    t2: datetime,
    model_sha256: str,
    cap: int = CAP_PER_SIDE,
) -> list[dict]:
    """One pack per alert, best first within each day. ``alerts`` holds no label."""
    detail = alerts.join(
        history.select([c for c in FIELDS if c != "timestamp"]),
        on="tx_index",
        how="inner",
        validate="1:1",
    )
    if detail.height != alerts.height:
        raise ValueError("Some alerts are not in the history.")
    keys = pl.concat([detail["from_account_key"], detail["to_account_key"]]).unique()
    earliest = detail["timestamp"].min() - timedelta(hours=WINDOW_HOURS)
    listed = keys.implode()
    near = history.filter(
        (pl.col("from_account_key").is_in(listed) | pl.col("to_account_key").is_in(listed))
        & (pl.col("timestamp") >= earliest)
    )
    detail = detail.sort(["day", "rank"])
    return [build_pack(row, near, t2, model_sha256, cap) for row in detail.iter_rows(named=True)]


def load_history(lazy: pl.LazyFrame, alerts: pl.DataFrame) -> pl.DataFrame:
    """The unlabelled rows of the alerts' accounts from 24 hours before the first alert.

    The filter runs before the collect, so the whole history is never held in memory.
    """
    ends = (
        lazy.filter(pl.col("tx_index").is_in(alerts["tx_index"].implode()))
        .select("from_account_key", "to_account_key")
        .collect()
    )
    keys = pl.concat([ends["from_account_key"], ends["to_account_key"]]).unique().implode()
    earliest = alerts["timestamp"].min() - timedelta(hours=WINDOW_HOURS)
    return lazy.filter(
        (pl.col("from_account_key").is_in(keys) | pl.col("to_account_key").is_in(keys))
        & (pl.col("timestamp") >= earliest)
    ).collect()


def sizes(values: list[int]) -> dict:
    return {"min": min(values), "median": statistics.median(values), "max": max(values)}


def summarise(packs: list[dict], check: dict, seconds: float) -> dict:
    """The report: counts and sizes only. No label and no pattern."""
    if not packs:
        raise ValueError("There are no packs to report.")
    per_pack = [
        sum(len(a["context"]["before"]) + len(a["context"]["after"]) for a in p["accounts"])
        for p in packs
    ]
    sides = ("before", "after")
    lists = [
        (len(a["context"][side]), a["left_out"][side], side)
        for p in packs
        for a in p["accounts"]
        for side in sides
    ]
    cap = packs[0]["rules"]["cap_per_side"]
    exactly_cap = [item for item in lists if item[0] == cap]
    left_out = [item for item in lists if item[1] > 0]
    by_side = {side: sum(n for _, n, s in lists if s == side) for side in sides}
    with_cap_size = sum(
        1 for p in packs if any(len(a["context"][s]) == cap for a in p["accounts"] for s in sides)
    )
    with_left_out = sum(
        1 for p in packs if any(a["left_out"][s] > 0 for a in p["accounts"] for s in sides)
    )
    peak = peak_memory_mb()
    return {
        "scope": "Validation (7-8 September). Built from the transaction data alone.",
        "schema_version": SCHEMA_VERSION,
        "rules": {"window_hours": WINDOW_HOURS, "cap_per_side": CAP_PER_SIDE},
        "model_check": check,
        "packs": len(packs),
        "packs_by_day": {
            day: sum(1 for p in packs if p["alert"]["day"] == day)
            for day in sorted({p["alert"]["day"] for p in packs})
        },
        "context_rows_per_pack": sizes(per_pack),
        "context_lists": len(lists),
        "lists_holding_exactly_cap_rows": len(exactly_cap),
        "lists_with_rows_left_out": len(left_out),
        "packs_with_a_list_holding_cap_rows": with_cap_size,
        "packs_with_rows_left_out": with_left_out,
        "rows_left_out": {**by_side, "total": sum(by_side.values())},
        "run": {
            "total_seconds": round(seconds, 2),
            "peak_memory_mb": peak,
            "above_limit": peak > MEMORY_LIMIT_MIB,
        },
    }


def write_packs(packs: list[dict], folder: str | Path) -> None:
    """Validate and write one file per alert, replacing any earlier packs in the folder."""
    for pack in packs:
        validate_pack(pack)  # Every pack is checked before any old pack is removed.
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("alert_*.json"):
        old.unlink()
    for pack in packs:
        write_json(folder / f"alert_{pack['alert']['tx_index']:07d}.json", pack)


def run(
    parquet_path: str | Path = PARQUET_PATH,
    split_path: str | Path = SPLIT_PATH,
    features_dir: str | Path = FEATURES_DIR,
    results_path: str | Path = RESULTS_PATH,
    model_path: str | Path = MODEL_PATH,
    packs_dir: str | Path = PACKS_DIR,
    report_path: str | Path = REPORT_PATH,
) -> dict:
    """Refit and check the model, build every pack, write them and the report.

    Raises ``HashMismatch`` before anything is written if the refit is not the frozen model.
    """
    start = time.perf_counter()
    alerts, check = score_validation(
        parquet_path, split_path, features_dir, model_path, results_path
    )
    _, t2 = read_boundaries(split_path)
    history = load_history(
        scan_history("validation", parquet_path, split_path).select(FIELDS), alerts
    )
    packs = build_packs(alerts, history, t2, check["refit_sha256"])
    write_packs(packs, packs_dir)
    report = summarise(packs, check, time.perf_counter() - start)
    write_json(report_path, report)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--packs-dir", default=PACKS_DIR)
    parser.add_argument("--report", default=REPORT_PATH)
    args = parser.parse_args(argv)
    try:
        report = run(packs_dir=args.packs_dir, report_path=args.report)
    except HashMismatch as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from None
    print(f"Written: {report['packs']} packs in {args.packs_dir} and {args.report}")


if __name__ == "__main__":
    main()
