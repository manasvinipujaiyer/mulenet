"""Week 12 candidate change: leave 1 September out of the training rows.

Decided by the keep rule on validation. Later rows still use that day's transactions as
history, because the features are not recomputed. The method is in ``docs/model.md``.

Run from the repository root: ``uv run python -m mulenet.candidates``
"""

import argparse
import json
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

from mulenet.data import PARQUET_PATH, SPLIT_PATH, load_split
from mulenet.model import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    KEPT_FEATURES,
    NUM_ROUNDS,
    PARAMS,
    bootstrap_f1,
    compare,
    keep_group,
    labels_array,
    load_table,
    metrics,
    run_model,
)
from mulenet.questions import memory_warning
from mulenet.runtime import peak_memory_mb, write_json


def first_day_rows(
    parquet_path: str | Path = PARQUET_PATH, split_path: str | Path = SPLIT_PATH
) -> pl.Series:
    """``tx_index`` of the train rows on the first date of the data."""
    anchor = pl.Series([json.loads(Path(split_path).read_text(encoding="utf-8"))["anchor"]])
    start = anchor.str.to_datetime()[0]
    return (
        load_split("train", parquet_path, split_path)
        .filter(pl.col("timestamp") < start + timedelta(days=1))
        .select("tx_index")
        .collect()["tx_index"]
    )


def day_zero(
    train: pl.DataFrame,
    validation: pl.DataFrame,
    first_day: pl.Series,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict:
    """Training without the first day against training with it, on validation."""
    later = train.filter(~pl.col("tx_index").is_in(first_day.implode()))
    runs = {
        "with_day0": run_model(train, validation, KEPT_FEATURES),
        "without_day0": run_model(later, validation, KEPT_FEATURES),
    }
    labels = labels_array(validation)
    everyone = np.ones(len(labels), dtype=bool)
    inputs = {name: (run.pop("validation_flagged"), everyone) for name, run in runs.items()}
    f1 = {name: metrics(labels, *pair)["f1"] for name, pair in inputs.items()}
    comparison = compare("without_day0", "with_day0", bootstrap_f1(labels, inputs, resamples), f1)
    return {
        "day0_train_rows": train.height - later.height,
        "day0_train_laundering": int(labels_array(train).sum() - labels_array(later).sum()),
        "runs": runs,
        "comparison": comparison,
        "exclude_day0": keep_group(comparison["f1_difference"], comparison["ci95"][0]),
    }


def build_report(
    features_dir: str | Path = "data/features",
    parquet_path: str | Path = PARQUET_PATH,
    split_path: str | Path = SPLIT_PATH,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict:
    start = time.perf_counter()
    train = load_table("train", features_dir, parquet_path, split_path)
    validation = load_table("validation", features_dir, parquet_path, split_path)
    result = day_zero(train, validation, first_day_rows(parquet_path, split_path), resamples)
    return {
        "scope": "Train and validation only. No test-period row is read.",
        "method": "docs/model.md",
        "model": {"rounds": NUM_ROUNDS, **{k: v for k, v in PARAMS.items() if k != "verbose"}},
        "bootstrap": {"resamples": resamples, "seed": BOOTSTRAP_SEED},
        "features": KEPT_FEATURES,
        "keep_decision_used_validation_labels": True,
        "day_zero": result,
        "limits": [
            "Validation has been reused for several decisions, so its F1 is optimistic.",
            "One fit per run. The bootstrap treats transactions as independent and ignores "
            "fit-to-fit variation, so the interval is too narrow.",
        ],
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
    parser.add_argument("--report", default="reports/week12_candidates.json")
    args = parser.parse_args(argv)

    report = build_report(args.features_dir, args.parquet, args.split)
    write_json(args.report, report)
    print(json.dumps(report, indent=2))
    if warning := memory_warning(report["run"]["peak_memory_mb"]):
        print(warning)


if __name__ == "__main__":
    main()
