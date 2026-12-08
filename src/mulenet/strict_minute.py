"""The kept model on strict-minute features, next to the primary version.

A sensitivity check only: no decision depends on it. Train and validation only. Strict-minute
features use only transactions strictly before a row's minute (see ``docs/features.md``).
The method is in ``docs/model.md``.

Run from the repository root: ``uv run python -m mulenet.strict_minute``
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from mulenet.data import PARQUET_PATH, SPLIT_PATH
from mulenet.features import FEATURE_COLUMNS, build_features
from mulenet.model import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    KEPT_FEATURES,
    LABEL_COLUMN,
    NUM_ROUNDS,
    PARAMS,
    SENDER_COLUMN,
    bootstrap_f1,
    compare,
    features_matrix,
    labels_array,
    load_table,
    metrics,
    run_model,
)
from mulenet.runtime import peak_memory_mb, write_json

MEMORY_LIMIT_MB = 4096
MEMORY_FLAG_MB = 3072


def with_features(table: pl.DataFrame, features: pl.DataFrame) -> pl.DataFrame:
    """The same rows, label and sender key, with the feature columns replaced."""
    if features.height != table.height or not (table["tx_index"] == features["tx_index"]).all():
        raise ValueError("The feature table does not hold the same rows as the table.")
    return table.select("tx_index", SENDER_COLUMN, LABEL_COLUMN).hstack(
        features.select(FEATURE_COLUMNS)
    )


def changed_rows(primary: pl.DataFrame, strict: pl.DataFrame) -> dict:
    """How many rows have a different value in any kept feature, and in each one."""
    differs = {}
    first, second = features_matrix(primary, KEPT_FEATURES), features_matrix(strict, KEPT_FEATURES)
    for k, name in enumerate(KEPT_FEATURES):
        same = (first[:, k] == second[:, k]) | (np.isnan(first[:, k]) & np.isnan(second[:, k]))
        differs[name] = ~same
    any_change = np.any(list(differs.values()), axis=0)
    return {
        "rows": primary.height,
        "any_kept_feature": int(any_change.sum()),
        "share": float(any_change.mean()),
        "by_feature": {name: int(flag.sum()) for name, flag in differs.items()},
    }


def run_strict(
    train: pl.DataFrame,
    validation: pl.DataFrame,
    strict_train: pl.DataFrame,
    strict_validation: pl.DataFrame,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict:
    """Fit the kept model on primary and on strict-minute features; compare on validation."""
    train_s = with_features(train, strict_train)
    validation_s = with_features(validation, strict_validation)
    primary = run_model(train, validation, KEPT_FEATURES)
    strict = run_model(train_s, validation_s, KEPT_FEATURES)

    labels = labels_array(validation)
    everyone = np.ones(len(labels), dtype=bool)
    inputs = {
        "primary": (primary["validation_flagged"], everyone),
        "strict_minute": (strict["validation_flagged"], everyone),
    }
    f1 = {name: metrics(labels, *pair)["f1"] for name, pair in inputs.items()}
    draws = bootstrap_f1(labels, inputs, resamples)
    comparison = compare("strict_minute", "primary", draws, f1)
    for run in (primary, strict):
        del run["validation_flagged"]
    return {
        "features": KEPT_FEATURES,
        "runs": {"primary": primary, "strict_minute": strict},
        "comparison": comparison,
        "changed_rows": {
            "train": changed_rows(train, train_s),
            "validation": changed_rows(validation, validation_s),
        },
    }


def build_report(
    features_dir: str | Path = "data/features",
    parquet_path: str | Path = PARQUET_PATH,
    split_path: str | Path = SPLIT_PATH,
    week11_report: str | Path = "reports/week11_ablation.json",
) -> dict:
    start = time.perf_counter()
    train = load_table("train", features_dir, parquet_path, split_path)
    validation = load_table("validation", features_dir, parquet_path, split_path)
    # Refuses the input if any timestamp is not a whole minute.
    _, strict = build_features(parquet_path, split_path, strict_minute=True)
    result = run_strict(train, validation, strict["train"], strict["validation"])

    # The kept model on primary features is the Week 11 "without round" run, refitted here.
    reference = json.loads(Path(week11_report).read_text(encoding="utf-8"))
    week11_f1 = reference["runs"]["without_round"]["validation"]["f1"]
    refit_f1 = result["runs"]["primary"]["validation"]["f1"]
    return {
        "scope": "Train and validation only. No test-period row is read.",
        "purpose": "Sensitivity check only. No decision is taken from it.",
        "method": "docs/model.md",
        "model": {"rounds": NUM_ROUNDS, **{k: v for k, v in PARAMS.items() if k != "verbose"}},
        "bootstrap": {"resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED},
        **result,
        "week11_check": {
            "week11_without_round_validation_f1": week11_f1,
            "refit_primary_validation_f1": refit_f1,
            "identical": week11_f1 == refit_f1,
        },
        "limits": [
            "A sensitivity check, not a guaranteed bound: the refitted model can score better "
            "or worse than the primary one.",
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
    parser.add_argument("--report", default="reports/week12_strict_minute.json")
    args = parser.parse_args(argv)

    report = build_report(args.features_dir, args.parquet, args.split)
    write_json(args.report, report)
    print(json.dumps(report, indent=2))
    peak = report["run"]["peak_memory_mb"]
    if peak > MEMORY_LIMIT_MB:
        print(f"WARNING: peak memory is above {MEMORY_LIMIT_MB} MB. Stop and report this.")
    elif peak > MEMORY_FLAG_MB:
        print(f"FLAG: peak memory is above {MEMORY_FLAG_MB} MB (3 GB). Report this.")


if __name__ == "__main__":
    main()
