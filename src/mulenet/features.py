"""Per-transaction network features for the train and validation rows.

Definitions are in ``docs/features.md``. A row at time t uses only other
transactions at or before t. No labels and no pattern files are read.

Run from the repository root: ``uv run python -m mulenet.features``
"""

import argparse
import itertools
import json
import time
from collections import defaultdict, deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from operator import itemgetter
from pathlib import Path

import numpy as np
import polars as pl

from mulenet.data import PARQUET_PATH, SPLIT_PATH, read_boundaries, scan_history
from mulenet.guards import refuse_li
from mulenet.runtime import peak_memory_mb, write_json
from mulenet.split import split_predicates

# Times are integer microseconds.
MINUTE = 60 * 1_000_000
DAY = 24 * 60 * MINUTE
FAN_WINDOWS = {"1d": DAY, "7d": 7 * DAY}
FLOW_WINDOW = DAY
# Amounts are summed as whole millionths, so running totals stay exact.
AMOUNT_UNITS = 1_000_000
# Rows turned into Python objects at a time, which limits memory.
CHUNK_ROWS = 500_000
MEMORY_LIMIT_MB = 4096
# At one timestamp, money moving (in or out) is recorded before any row is scored.
INFLOW, OUTFLOW, SCORE = 0, 1, 2

INPUT_COLUMNS = [
    "tx_index",
    "timestamp",
    "from_account_key",
    "to_account_key",
    "amount_received",
    "receiving_currency",
    "amount_paid",
    "payment_currency",
]
FEATURE_COLUMNS = [
    "fan_in_1d",
    "fan_in_7d",
    "fan_out_1d",
    "fan_out_7d",
    "minutes_since_last_in",
    "inflow_share_left_24h",
    "is_round_100",
    "is_round_1000",
    "is_self_transfer",
]
QUANTILES = (0.25, 0.5, 0.75, 0.95, 0.99)


def stream(*arrays: np.ndarray) -> Iterator[tuple]:
    """Rows of equal-length arrays as tuples of Python values, a chunk at a time."""
    for start in range(0, len(arrays[0]), CHUNK_ROWS):
        chunk = [array[start : start + CHUNK_ROWS].tolist() for array in arrays]
        yield from zip(*chunk, strict=True)


def shared_codes(first: pl.Series, second: pl.Series) -> tuple[np.ndarray, np.ndarray]:
    """Integer codes for two text columns, equal exactly where the text is equal."""
    both = pl.concat([first.cast(pl.String), second.cast(pl.String)])
    codes = both.cast(pl.Categorical).to_physical().to_numpy()
    return codes[: len(first)], codes[len(first) :]


def distinct_counterparties(
    account: np.ndarray,
    counterparty: np.ndarray,
    times: np.ndarray,
    in_history: np.ndarray,
    window: int,
    strict_minute: bool = False,
) -> np.ndarray:
    """For each row, the distinct counterparties of its account in ``[t - window, t]``.

    Only rows marked ``in_history`` count, and never the row being scored. In strict-minute
    mode the window holds only transactions strictly before ``t``, so rows at the same
    time are never counted.
    """
    result = np.zeros(len(account), dtype=np.uint32)
    order = np.lexsort((times, account))
    rows = stream(account[order], times[order], counterparty[order], in_history[order], order)

    current = None
    recent: deque = deque()
    counts: dict[int, int] = {}

    def record(now: int, block: list) -> None:
        for _, _, other, history, _ in block:
            if history:
                recent.append((now, other))
                counts[other] = counts.get(other, 0) + 1

    for (owner, now), same_time in itertools.groupby(rows, key=itemgetter(0, 1)):
        if owner != current:
            current, recent, counts = owner, deque(), {}
        block = list(same_time)
        if not strict_minute:
            record(now, block)
        while recent and recent[0][0] < now - window:
            _, old = recent.popleft()
            counts[old] -= 1
            if not counts[old]:
                del counts[old]
        for _, _, other, history, row in block:
            if strict_minute:
                result[row] = len(counts)
            else:
                # Drop the counterparty if the row being scored is its only transaction.
                only_itself = history and counts[other] == 1
                result[row] = len(counts) - only_itself
        if strict_minute:
            # Added only after scoring, so this block never sees itself.
            record(now, block)
    return result


@dataclass
class Balance:
    """One account's recent money in one currency, in whole millionths."""

    inflows: deque = field(default_factory=deque)
    outflows: deque = field(default_factory=deque)
    received: int = 0
    paid: int = 0

    def share_left(self, now: int, own_payment: int) -> float | None:
        """Share of the window's inflow paid out again since its first inflow."""
        while self.inflows and self.inflows[0][0] < now - FLOW_WINDOW:
            self.received -= self.inflows.popleft()[1]
        if not self.received:
            # Payments stay queued; a later inflow discards the ones older than it.
            return None
        # The first inflow only moves forward, so older payments can be discarded.
        first_inflow = self.inflows[0][0]
        while self.outflows and self.outflows[0][0] < first_inflow:
            self.paid -= self.outflows.popleft()[1]
        return min(1.0, (self.paid - own_payment) / self.received)


def flow_features(
    sender: np.ndarray,
    receiver: np.ndarray,
    times: np.ndarray,
    paid: np.ndarray,
    paid_currency: np.ndarray,
    received: np.ndarray,
    received_currency: np.ndarray,
    in_history: np.ndarray,
    strict_minute: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Minutes since the sender's last inflow, and the share of recent inflow already gone.

    Missing values are NaN. In strict-minute mode a row is scored before any money moving
    at its own time is recorded, so only strictly earlier transactions count.
    """
    count = len(sender)
    history = np.flatnonzero(in_history)
    # Each history row is money in for its receiver and money out for its sender.
    account = np.concatenate([receiver[history], sender[history], sender])
    when = np.concatenate([times[history], times[history], times])
    kind = np.repeat(
        np.array([INFLOW, OUTFLOW, SCORE], dtype=np.int8), [len(history), len(history), count]
    )
    currency = np.concatenate([received_currency[history], paid_currency[history], paid_currency])
    # When scoring a row, "amount" is its own payment, which must not count. In
    # strict-minute mode it is not recorded yet when the row is scored: nothing to remove.
    own_payment = np.zeros(count) if strict_minute else np.where(in_history, paid, 0.0)
    amount = np.concatenate([received[history], paid[history], own_payment])
    row = np.concatenate([history, history, np.arange(count)])
    # At one timestamp: money first (primary), or the score first (strict-minute).
    precedence = np.where(kind == SCORE, -1, kind) if strict_minute else kind
    order = np.lexsort((precedence, when, account))
    events = stream(
        account[order], when[order], kind[order], currency[order], amount[order], row[order]
    )

    minutes = np.full(count, np.nan)
    share = np.full(count, np.nan)
    current = None
    last_inflow = None
    balances: defaultdict[int, Balance] = defaultdict(Balance)
    for owner, now, what, code, value, index in events:
        if owner != current:
            current, last_inflow, balances = owner, None, defaultdict(Balance)
        balance = balances[code]
        units = round(value * AMOUNT_UNITS)
        if what == INFLOW:
            balance.inflows.append((now, units))
            balance.received += units
            last_inflow = now
        elif what == OUTFLOW:
            balance.outflows.append((now, units))
            balance.paid += units
        else:
            if last_inflow is not None:
                minutes[index] = (now - last_inflow) / MINUTE
            left = balance.share_left(now, units)
            if left is not None:
                share[index] = left
    return minutes, share


def misaligned_rows(timestamps: pl.Series) -> int:
    """How many timestamps are not on a whole minute."""
    times = timestamps.cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()
    return int((times % MINUTE != 0).sum())


def compute_features(transactions: pl.DataFrame, strict_minute: bool = False) -> pl.DataFrame:
    """Features for every given row, using only the given rows as history.

    Reads the columns in ``INPUT_COLUMNS`` and nothing else. The result holds
    ``tx_index`` (a join key, not a feature) and ``FEATURE_COLUMNS``.

    With ``strict_minute`` every feature uses only transactions strictly before the row's
    own minute. That equals "timestamp < t" only if timestamps are whole minutes, so any
    other timestamp is refused.
    """
    data = transactions.select(INPUT_COLUMNS)
    if strict_minute and (bad := misaligned_rows(data["timestamp"])):
        raise ValueError(f"{bad} timestamps are not whole minutes; strict-minute is undefined.")
    sender, receiver = shared_codes(data["from_account_key"], data["to_account_key"])
    paid_currency, received_currency = shared_codes(
        data["payment_currency"], data["receiving_currency"]
    )
    # The windows are in microseconds, whatever unit the column arrives in.
    times = data["timestamp"].cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()
    # Self-transfers are scored but never count as history.
    in_history = sender != receiver

    columns: dict[str, pl.Series | np.ndarray] = {"tx_index": data["tx_index"]}
    for suffix, window in FAN_WINDOWS.items():
        columns[f"fan_in_{suffix}"] = distinct_counterparties(
            receiver, sender, times, in_history, window, strict_minute
        )
        columns[f"fan_out_{suffix}"] = distinct_counterparties(
            sender, receiver, times, in_history, window, strict_minute
        )
    minutes, share = flow_features(
        sender,
        receiver,
        times,
        data["amount_paid"].to_numpy(),
        paid_currency,
        data["amount_received"].to_numpy(),
        received_currency,
        in_history,
        strict_minute,
    )
    for name, values in (("minutes_since_last_in", minutes), ("inflow_share_left_24h", share)):
        columns[name] = pl.Series(name, values, nan_to_null=True)
    amount = data["amount_paid"]
    for unit in (100, 1000):
        columns[f"is_round_{unit}"] = ((amount > 0) & (amount % unit == 0)).cast(pl.UInt8)
    columns["is_self_transfer"] = (~in_history).astype(np.uint8)
    return pl.DataFrame(columns).select("tx_index", *FEATURE_COLUMNS).sort("tx_index")


def summarise(frame: pl.DataFrame) -> dict[str, dict]:
    """Missing count and distribution of every feature."""
    result = {}
    for name in FEATURE_COLUMNS:
        column = pl.col(name)
        result[name] = frame.select(
            column.null_count().alias("missing"),
            column.mean().alias("mean"),
            column.min().alias("min"),
            *(column.quantile(q, "linear").alias(f"p{q * 100:g}") for q in QUANTILES),
            column.max().alias("max"),
        ).row(0, named=True)
    return result


def build_features(
    parquet_path: str | Path = PARQUET_PATH,
    split_path: str | Path = SPLIT_PATH,
    strict_minute: bool = False,
) -> tuple[dict, dict[str, pl.DataFrame]]:
    """Return the aggregate report and the features of the train and validation rows."""
    start = time.perf_counter()
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    t1, t2 = read_boundaries(split_path)
    # Everything before t2: the rows to score and all the history they may use.
    history = scan_history("validation", parquet_path, split_path).select(INPUT_COLUMNS).collect()
    load_seconds = time.perf_counter() - start
    features = compute_features(history, strict_minute)
    feature_seconds = time.perf_counter() - start - load_seconds

    frames = {}
    predicates = split_predicates(t1, t2)
    for name in ("train", "validation"):
        keys = history.filter(predicates[name]).select("tx_index")
        frames[name] = features.join(keys, on="tx_index", how="semi").sort("tx_index")
        if frames[name].height != split["splits"][name]["rows"]:
            raise ValueError(f"The {name} row count differs from the split file.")

    report = {
        "scope": "Rows before t2 (train and validation). No labels or pattern files are read.",
        "definitions": "docs/features.md",
        "t1": split["t1"],
        "t2": split["t2"],
        "rows": {
            **{name: frame.height for name, frame in frames.items()},
            "total": features.height,
        },
        "features": {
            "all": summarise(features),
            **{name: summarise(frame) for name, frame in frames.items()},
        },
        "run": {
            "load_seconds": round(load_seconds, 2),
            "feature_seconds": round(feature_seconds, 2),
            "total_seconds": round(time.perf_counter() - start, 2),
            "peak_memory_mb": peak_memory_mb(),
        },
    }
    if strict_minute:
        report["time_rule"] = "strict-minute: history strictly before the row's minute"
    return report, frames


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--parquet", default=PARQUET_PATH)
    parser.add_argument("--split", default=SPLIT_PATH)
    parser.add_argument("--output-dir", default="data/features")
    parser.add_argument("--report", default="reports/week10_features.json")
    args = parser.parse_args(argv)

    # Checked before the computation, not after it.
    output_dir = refuse_li(args.output_dir)
    report, frames = build_features(args.parquet, args.split)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.write_parquet(output_dir / f"{name}.parquet")
    # Measured again, to include writing the files.
    report["run"]["peak_memory_mb"] = peak_memory_mb()
    write_json(args.report, report)
    print(json.dumps(report, indent=2))
    if report["run"]["peak_memory_mb"] > MEMORY_LIMIT_MB:
        print(f"WARNING: peak memory is above {MEMORY_LIMIT_MB} MB. Stop and report this.")


if __name__ == "__main__":
    main()
