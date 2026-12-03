"""Why do train and validation rows differ in three feature quantities?

Compares the missing rate of ``minutes_since_last_in``, the missing rate of
``inflow_share_left_24h`` and the self-transfer share, by calendar day and on
matched history. Train and validation rows only. No labels are loaded: the history
loader drops the label column, and no pattern file is read.

Run from the repository root: ``uv run python -m mulenet.diagnostics``
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from mulenet.data import PARQUET_PATH, SPLIT_PATH, read_boundaries, scan_history
from mulenet.features import shared_codes
from mulenet.guards import refuse_li
from mulenet.runtime import peak_memory_mb, write_json

MEMORY_LIMIT_MB = 4096
SPLITS = ("train", "validation")
# Lower edges of the buckets: 0, 1, 2-4, 5-19, 20 or more earlier transactions.
BUCKET_EDGES = [1, 2, 5, 20]
BUCKET_LABELS = ["0", "1", "2-4", "5-19", "20+"]
MIN_CELL_ROWS = 500
NEGLIGIBLE_GAP = 0.01
EXPLAINED_SHARE = 0.25
TOP_ACCOUNTS = 10
VERDICTS = {
    "a": "(a) explained by timeline position",
    "b": "(b) not explained",
    "c": "(c) a data problem",
}


def prior_counts(sender: np.ndarray, receiver: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Earlier non-self transactions of each row's sender account, as sender or receiver.

    Uses the feature history rule: transactions at or before the row's time, never the
    row itself, self-transfers never counted. Inputs are integer account codes and times.
    """
    non_self = sender != receiver
    unique_times, rank = np.unique(times, return_inverse=True)
    width = len(unique_times)
    events = np.sort(
        np.concatenate([sender[non_self], receiver[non_self]]).astype(np.int64) * width
        + np.concatenate([rank[non_self], rank[non_self]])
    )
    own = sender.astype(np.int64) * width
    upto = np.searchsorted(events, own + rank, side="right")
    before = np.searchsorted(events, own, side="left")
    # A non-self row is in its own sender's events once; it must not count itself.
    return upto - before - non_self.astype(np.int64)


def bucket_of(counts: np.ndarray) -> np.ndarray:
    return np.searchsorted(BUCKET_EDGES, counts, side="right")


def merge_buckets(
    train_rows: list[int], validation_rows: list[int], minimum: int = MIN_CELL_ROWS
) -> tuple[list[list[int]], list[dict]]:
    """Merge buckets with under ``minimum`` validation rows, or no train rows, into a neighbour.

    The neighbour is the adjacent one with fewer validation rows (the lower one on a tie).
    Returns the groups of original buckets and a record of each merge.
    """
    groups = [[i] for i in range(len(train_rows))]
    merges = []
    while len(groups) > 1:
        validation = [sum(validation_rows[i] for i in g) for g in groups]
        train = [sum(train_rows[i] for i in g) for g in groups]
        small = [k for k in range(len(groups)) if validation[k] < minimum or train[k] == 0]
        if not small:
            break
        k = small[0]
        options = [j for j in (k - 1, k + 1) if 0 <= j < len(groups)]
        other = sorted(options, key=validation.__getitem__)[0]
        low = min(k, other)
        merges.append(
            {
                "merged": [BUCKET_LABELS[i] for i in groups[low] + groups[low + 1]],
                "reason": f"validation rows {validation[k]}, train rows {train[k]}",
            }
        )
        groups[low : low + 2] = [groups[low] + groups[low + 1]]
    return groups, merges


def rate(flag: np.ndarray, group: np.ndarray, which: int) -> float:
    """Share of flagged rows in one group; NaN if the group has no rows."""
    rows = flag[group == which]
    return float(rows.mean()) if len(rows) else float("nan")


def reweigh(
    train_flag: np.ndarray,
    train_group: np.ndarray,
    validation_flag: np.ndarray,
    validation_group: np.ndarray,
    group_count: int,
) -> dict:
    """Raw gap, and the gap after weighting train's per-group rates to validation's mix."""
    train_rate, validation_rate = float(train_flag.mean()), float(validation_flag.mean())
    share = np.bincount(validation_group, minlength=group_count) / len(validation_group)
    rates = np.array([rate(train_flag, train_group, g) for g in range(group_count)])
    reweighted = float((share * np.nan_to_num(rates)).sum())
    return {
        "train_rate": train_rate,
        "validation_rate": validation_rate,
        "raw_gap": validation_rate - train_rate,
        "reweighted_train_rate": reweighted,
        "reweighted_gap": validation_rate - reweighted,
        "by_group": [
            {
                "train_rate": None if np.isnan(rates[g]) else float(rates[g]),
                "validation_rate": None
                if not (validation_group == g).any()
                else rate(validation_flag, validation_group, g),
                "validation_share": float(share[g]),
            }
            for g in range(group_count)
        ],
    }


def classify(quantities: dict[str, dict], mechanical_ok: bool) -> dict:
    """Apply the verdict rule fixed before any run."""
    if not mechanical_ok:
        return {"verdict": VERDICTS["c"], "reason": "A mechanical check failed."}
    judged = {name: abs(q["raw_gap"]) >= NEGLIGIBLE_GAP for name, q in quantities.items()}
    explained = {
        name: abs(q["reweighted_gap"]) <= EXPLAINED_SHARE * abs(q["raw_gap"])
        for name, q in quantities.items()
        if judged[name]
    }
    key = "a" if all(explained.values()) else "b"
    return {
        "verdict": VERDICTS[key],
        "non_negligible": [name for name, flag in judged.items() if flag],
        "negligible": [name for name, flag in judged.items() if not flag],
        "explained": explained,
        "reason": f"Explained means the re-weighted gap is at most {EXPLAINED_SHARE:.0%} of "
        f"the raw gap. Quantities with a raw gap under {NEGLIGIBLE_GAP * 100:g} percentage "
        "point are negligible and ignored; if all are, (a) holds trivially.",
    }


def load_frames(parquet_path, split_path, features_dir):
    """Per split: features joined to timestamps, day, prior-transaction counts and sender key."""
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    t1, t2 = read_boundaries(split_path)
    anchor = np.datetime64(split["anchor"])
    history = (
        scan_history("validation", parquet_path, split_path)
        .select("tx_index", "timestamp", "from_account_key", "to_account_key")
        .collect()
        .sort("tx_index")
    )
    sender, receiver = shared_codes(history["from_account_key"], history["to_account_key"])
    times = history["timestamp"].cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()
    history = history.with_columns(
        pl.Series("prior", prior_counts(sender, receiver, times)),
        (pl.col("timestamp") - pl.lit(anchor.astype("datetime64[us]").item()))
        .dt.total_days()
        .alias("day"),
    )
    frames = {}
    for name in SPLITS:
        features = pl.read_parquet(refuse_li(Path(features_dir) / f"{name}.parquet"))
        frames[name] = features.join(history, on="tx_index", how="inner").sort("tx_index")
    return split, (t1, t2), history, frames


def mechanical_checks(split: dict, bounds: tuple, history: pl.DataFrame, frames: dict) -> list:
    """Counts, gaps, duplicates and ranges, against ``splits/split_v1.json``."""
    t1, t2 = bounds
    observed = history.group_by("day").len().sort("day")
    days = observed["day"].to_list()
    expected = split["daily_transactions"][: split["t2_day"]]
    checks = [
        {
            "check": "daily counts equal split_v1.json",
            "ok": days == list(range(len(expected))) and observed["len"].to_list() == expected,
            "observed": observed["len"].to_list(),
            "expected": expected,
        },
        {
            "check": "tx_index has no duplicates",
            "ok": history["tx_index"].n_unique() == history.height,
        },
        {
            "check": "tx_index has no gaps",
            "ok": history.height > 0
            and history["tx_index"].min() == 0
            and history["tx_index"].max() == history.height - 1,
        },
    ]
    for name, low, high in (("train", None, t1), ("validation", t1, t2)):
        frame = frames[name]
        in_range = frame.height > 0 and (
            frame["timestamp"].max() < high and (low is None or frame["timestamp"].min() >= low)
        )
        checks.append(
            {
                "check": f"{name} rows equal split_v1.json and lie in range",
                "ok": frame.height == split["splits"][name]["rows"] and bool(in_range),
                "rows": frame.height,
                "expected_rows": split["splits"][name]["rows"],
            }
        )
    return checks


def by_day(frame: pl.DataFrame) -> list[dict]:
    return (
        frame.group_by("day")
        .agg(
            pl.len().alias("rows"),
            pl.col("minutes_since_last_in").is_null().mean().alias("minutes_missing_rate"),
            pl.col("inflow_share_left_24h").is_null().mean().alias("share_missing_rate"),
            (pl.col("is_self_transfer") == 1).mean().alias("self_transfer_share"),
        )
        .sort("day")
        .to_dicts()
    )


def top_self_transfer_share(frame: pl.DataFrame) -> dict:
    """Share of self-transfers from the ten accounts with the most. Keys are not reported."""
    selves = frame.filter(pl.col("is_self_transfer") == 1)
    if selves.is_empty():
        return {"self_transfers": 0, "top_accounts_share": None}
    counts = selves.group_by("from_account_key").len().sort("len", descending=True)
    return {
        "self_transfers": selves.height,
        "accounts": counts.height,
        "top_accounts": TOP_ACCOUNTS,
        "top_accounts_share": float(counts["len"].head(TOP_ACCOUNTS).sum() / selves.height),
    }


def indicators(frame: pl.DataFrame) -> dict[str, np.ndarray]:
    return {
        "minutes_since_last_in_missing": frame["minutes_since_last_in"].is_null().to_numpy(),
        "inflow_share_left_24h_missing": frame["inflow_share_left_24h"].is_null().to_numpy(),
        "self_transfer": (frame["is_self_transfer"] == 1).to_numpy(),
    }


def build_report(
    parquet_path: str | Path = PARQUET_PATH,
    split_path: str | Path = SPLIT_PATH,
    features_dir: str | Path = "data/features",
    minimum: int = MIN_CELL_ROWS,
) -> dict:
    start = time.perf_counter()
    split, bounds, history, frames = load_frames(parquet_path, split_path, features_dir)
    checks = mechanical_checks(split, bounds, history, frames)
    mechanical_ok = all(check["ok"] for check in checks)

    buckets = {name: bucket_of(frames[name]["prior"].to_numpy()) for name in SPLITS}
    bucket_rows = {
        name: np.bincount(buckets[name], minlength=len(BUCKET_LABELS)).tolist() for name in SPLITS
    }
    groups, merges = merge_buckets(bucket_rows["train"], bucket_rows["validation"], minimum)
    mapping = np.zeros(len(BUCKET_LABELS), dtype=np.int64)
    for index, group in enumerate(groups):
        mapping[group] = index
    train_flags, validation_flags = (indicators(frames[name]) for name in SPLITS)
    quantities = {
        name: reweigh(
            train_flags[name],
            mapping[buckets["train"]],
            validation_flags[name],
            mapping[buckets["validation"]],
            len(groups),
        )
        for name in train_flags
    }
    for quantity in quantities.values():
        for entry, group in zip(quantity["by_group"], groups, strict=True):
            entry["buckets"] = [BUCKET_LABELS[i] for i in group]

    return {
        "scope": "Train and validation rows only. No labels and no pattern files are loaded.",
        "definitions": "docs/features.md",
        "mechanical_checks": checks,
        "mechanical_ok": mechanical_ok,
        "by_day": {name: by_day(frames[name]) for name in SPLITS},
        "matched_history": {
            "matching": "Earlier non-self transactions of the sender account, as sender or "
            "receiver, by the feature history rule.",
            "buckets": BUCKET_LABELS,
            "rows_per_bucket": bucket_rows,
            "minimum_validation_rows": minimum,
            "merges": merges,
            "groups": [[BUCKET_LABELS[i] for i in group] for group in groups],
            "quantities": quantities,
        },
        "self_transfer_concentration": {
            name: top_self_transfer_share(frames[name]) for name in SPLITS
        },
        "conclusion": classify(quantities, mechanical_ok),
        "run": {
            "total_seconds": round(time.perf_counter() - start, 2),
            "peak_memory_mb": peak_memory_mb(),
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--parquet", default=PARQUET_PATH)
    parser.add_argument("--split", default=SPLIT_PATH)
    parser.add_argument("--features-dir", default="data/features")
    parser.add_argument("--report", default="reports/week11_diagnostics.json")
    args = parser.parse_args(argv)

    report = build_report(args.parquet, args.split, args.features_dir)
    write_json(args.report, report)
    print(json.dumps(report, indent=2))
    if report["run"]["peak_memory_mb"] > MEMORY_LIMIT_MB:
        print(f"WARNING: peak memory is above {MEMORY_LIMIT_MB} MB. Stop and report this.")


if __name__ == "__main__":
    main()
