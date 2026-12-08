"""Week 12 open questions about the kept model. Informational: no decision depends on them.

Train and validation only. The method is in ``docs/model.md``.

Run from the repository root: ``uv run python -m mulenet.questions``
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from mulenet.data import PARQUET_PATH, SPLIT_PATH, read_boundaries, scan_history
from mulenet.diagnostics import BUCKET_LABELS, bucket_of, prior_counts
from mulenet.features import AMOUNT_UNITS, FLOW_WINDOW, INPUT_COLUMNS, shared_codes
from mulenet.model import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    GROUPS,
    KEPT_FEATURES,
    NUM_ROUNDS,
    PARAMS,
    SENDER_COLUMN,
    bootstrap_f1,
    compare,
    labels_array,
    load_table,
    metrics,
    removal_counts,
    run_model,
)
from mulenet.runtime import peak_memory_mb, write_json

MEMORY_LIMIT_MB = 4096
MEMORY_FLAG_MB = 3072
TOP_SENDERS = 100
GAP_BUCKET = "5-19"
SPLITS = ("train", "validation")


def top_senders(train: pl.DataFrame, count: int = TOP_SENDERS) -> pl.DataFrame:
    """Senders with the highest maximum ``fan_out_7d`` on train; ties by key ascending."""
    return (
        train.group_by(SENDER_COLUMN)
        .agg(pl.col("fan_out_7d").max().alias("peak"))
        .sort(["peak", SENDER_COLUMN], descending=[True, False])
        .head(count)
    )


def extreme_senders(
    train: pl.DataFrame,
    validation: pl.DataFrame,
    baseline: dict,
    resamples: int = BOOTSTRAP_RESAMPLES,
    count: int = TOP_SENDERS,
) -> dict:
    """The kept model with the top senders' rows removed from train and validation."""
    top = top_senders(train, count)
    keys = top[SENDER_COLUMN].implode()
    train_mask = train[SENDER_COLUMN].is_in(keys).to_numpy()
    validation_mask = validation[SENDER_COLUMN].is_in(keys).to_numpy()
    removed = run_model(
        train.filter(pl.Series(~train_mask)),
        validation.filter(pl.Series(~validation_mask)),
        KEPT_FEATURES,
    )
    labels = labels_array(validation)
    flagged = np.zeros(validation.height, dtype=bool)
    flagged[~validation_mask] = removed.pop("validation_flagged")
    inputs = {
        "removed": (flagged, ~validation_mask),
        "all_rows": (baseline["validation_flagged"], np.ones(validation.height, dtype=bool)),
    }
    f1 = {name: metrics(labels, *pair)["f1"] for name, pair in inputs.items()}
    return {
        "senders": top.height,
        "lowest_peak_fan_out_7d": int(top["peak"].min()),
        "train": removal_counts(train, train_mask),
        "validation": removal_counts(validation, validation_mask),
        "run_removed": removed,
        "comparison": compare("removed", "all_rows", bootstrap_f1(labels, inputs, resamples), f1),
        "note": "Removing rows changes the base rate. Only the within-run comparison means "
        "anything. A drop is not evidence about busy accounts.",
    }


def seven_day_by_day(
    train: pl.DataFrame,
    validation: pl.DataFrame,
    days: np.ndarray,
    baseline: dict,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict:
    """With against without the 7-day features, separately on each validation date.

    ``days`` holds each validation row's date. One set of bootstrap draws over all
    validation rows serves every date; a date's F1 counts only its own drawn rows.
    """
    columns = [c for c in KEPT_FEATURES if c not in GROUPS["7-day"]]
    without = run_model(train, validation, columns)
    labels = labels_array(validation)
    flags = {
        "with_7day": baseline["validation_flagged"],
        "without_7day": without["validation_flagged"],
    }
    dates = sorted(set(days.tolist()))
    inputs = {
        f"{name} {date}": (flagged, days == date)
        for date in dates
        for name, flagged in flags.items()
    }
    scores = {name: metrics(labels, *pair) for name, pair in inputs.items()}
    draws = bootstrap_f1(labels, inputs, resamples)
    f1 = {name: score["f1"] for name, score in scores.items()}
    return {
        "threshold_without_7day": without["threshold"],
        "days": {
            date: {
                **{name: scores[f"{name} {date}"] for name in flags},
                "comparison": compare(f"with_7day {date}", f"without_7day {date}", draws, f1),
            }
            for date in dates
        },
    }


def has_recent_inflow(history: pl.DataFrame, inflows: pl.DataFrame, by: list[str]) -> np.ndarray:
    """Whether each history row's sender received something in ``[t - 24 h, t]``.

    ``history`` is sorted by time. ``by`` names the key columns shared with ``inflows``.
    """
    rows = history.select("tx_index", "time", *by)
    latest = rows.join_asof(
        inflows.sort("time").select(*by, "time", pl.col("time").alias("inflow_time")),
        on="time",
        by=by,
        strategy="backward",
        check_sortedness=False,
    ).sort("tx_index")
    recent = latest["time"] - latest["inflow_time"] <= FLOW_WINDOW
    return recent.fill_null(False).to_numpy()


def inflow_gap_reasons(history: pl.DataFrame, features: dict[str, pl.DataFrame]) -> dict:
    """Why ``inflow_share_left_24h`` is missing for senders with 5-19 earlier transactions.

    ``history`` holds ``INPUT_COLUMNS`` for every row before t2. No labels are used. The
    two reasons are worked out from the transactions, not from the feature, so their sum
    matching the feature's missing count is a real check.
    """
    data = history.sort("tx_index")
    sender, receiver = shared_codes(data["from_account_key"], data["to_account_key"])
    paid, received = shared_codes(data["payment_currency"], data["receiving_currency"])
    times = data["timestamp"].cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()
    rows = pl.DataFrame(
        {"tx_index": data["tx_index"], "time": times, "account": sender, "currency": paid}
    ).sort("time", "tx_index")
    inflows = pl.DataFrame(
        {
            "time": times,
            "account": receiver,
            "currency": received,
            "units": (data["amount_received"] * AMOUNT_UNITS).round(),
        }
    ).filter(pl.Series(sender != receiver))
    any_inflow = has_recent_inflow(rows, inflows, ["account"])
    # An inflow of nothing leaves the share undefined, so it is not a usable inflow in the
    # currency. The data before t2 holds no zero-amount inflow.
    same_currency = has_recent_inflow(
        rows, inflows.filter(pl.col("units") > 0), ["account", "currency"]
    )
    reasons = pl.DataFrame(
        {
            "tx_index": data["tx_index"],
            "bucket": bucket_of(prior_counts(sender, receiver, times)),
            "no_inflow": ~any_inflow,
            "other_currency_only": any_inflow & ~same_currency,
        }
    )
    result = {}
    for name, frame in features.items():
        joined = frame.select("tx_index", "inflow_share_left_24h").join(
            reasons, on="tx_index", how="inner", validate="1:1"
        )
        if joined.height != frame.height:
            raise ValueError(f"The {name} features and the history hold different rows.")
        bucket = joined.filter(pl.col("bucket") == BUCKET_LABELS.index(GAP_BUCKET))
        missing = int(bucket["inflow_share_left_24h"].is_null().sum())
        no_inflow = int(bucket["no_inflow"].sum())
        other = int(bucket["other_currency_only"].sum())
        if no_inflow + other != missing:
            raise ValueError(
                f"{name}: reasons {no_inflow} + {other} do not sum to {missing} missing values."
            )
        result[name] = {
            "bucket_rows": bucket.height,
            "missing": missing,
            "no_inflow_any_currency": no_inflow,
            "inflow_but_none_in_payment_currency": other,
        }
    return result


def train_days(train_history: pl.DataFrame) -> list[dict]:
    """Rows and self-transfer share of each train date. No labels."""
    return (
        train_history.group_by(pl.col("timestamp").dt.date().cast(pl.String).alias("date"))
        .agg(
            pl.len().alias("rows"),
            (pl.col("from_account_key") == pl.col("to_account_key"))
            .mean()
            .alias("self_transfer_share"),
        )
        .sort("date")
        .to_dicts()
    )


def build_report(
    features_dir: str | Path = "data/features",
    parquet_path: str | Path = PARQUET_PATH,
    split_path: str | Path = SPLIT_PATH,
    resamples: int = BOOTSTRAP_RESAMPLES,
    count: int = TOP_SENDERS,
) -> dict:
    start = time.perf_counter()
    t1, _ = read_boundaries(split_path)
    history = scan_history("validation", parquet_path, split_path).select(INPUT_COLUMNS).collect()
    train = load_table("train", features_dir, parquet_path, split_path)
    validation = load_table("validation", features_dir, parquet_path, split_path)

    days_by_row = history.select("tx_index", pl.col("timestamp").dt.date().cast(pl.String))
    days = (
        validation.select("tx_index")
        .join(days_by_row, on="tx_index", how="left", maintain_order="left")["timestamp"]
        .to_numpy()
    )
    gap = inflow_gap_reasons(history, {"train": train, "validation": validation})
    by_day = train_days(history.filter(pl.col("timestamp") < t1))
    del history, days_by_row

    baseline = run_model(train, validation, KEPT_FEATURES)
    extreme = extreme_senders(train, validation, baseline, resamples, count)
    seven_day = seven_day_by_day(train, validation, days, baseline, resamples)
    del baseline["validation_flagged"]
    return {
        "scope": "Train and validation only. No test-period row is read.",
        "purpose": "Informational. No decision is taken from these.",
        "method": "docs/model.md",
        "model": {"rounds": NUM_ROUNDS, **{k: v for k, v in PARAMS.items() if k != "verbose"}},
        "bootstrap": {"resamples": resamples, "seed": BOOTSTRAP_SEED},
        "features": KEPT_FEATURES,
        "baseline": baseline,
        "extreme_senders": extreme,
        "seven_day_by_day": seven_day,
        "inflow_gap_reasons": {"bucket": GAP_BUCKET, **gap},
        "train_days": by_day,
        "limits": [
            "Validation has been reused for several decisions, so its F1 is optimistic.",
            "One fit per run. The bootstrap treats transactions as independent and ignores "
            "fit-to-fit variation, so the intervals are too narrow.",
        ],
        "run": {
            "total_seconds": round(time.perf_counter() - start, 2),
            "peak_memory_mb": peak_memory_mb(),
        },
    }


def memory_warning(peak: float) -> str | None:
    if peak > MEMORY_LIMIT_MB:
        return f"WARNING: peak memory is above {MEMORY_LIMIT_MB} MB. Stop and report this."
    if peak > MEMORY_FLAG_MB:
        return f"FLAG: peak memory is above {MEMORY_FLAG_MB} MB (3 GB). Report this."
    return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--parquet", default=PARQUET_PATH)
    parser.add_argument("--split", default=SPLIT_PATH)
    parser.add_argument("--features-dir", default="data/features")
    parser.add_argument("--report", default="reports/week12_questions.json")
    args = parser.parse_args(argv)

    report = build_report(args.features_dir, args.parquet, args.split)
    write_json(args.report, report)
    print(json.dumps(report, indent=2))
    if warning := memory_warning(report["run"]["peak_memory_mb"]):
        print(warning)


if __name__ == "__main__":
    main()
