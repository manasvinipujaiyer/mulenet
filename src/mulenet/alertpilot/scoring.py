"""Refit the second model and rank the validation alerts.

The second model's frozen settings (fitted on 2-6 September, seed 0, the seven kept features,
the threshold rule unchanged) are refitted by the MuleNet v1 code and its SHA-256 is checked
against the seed-0 hash recorded in ``reports/test_results.json``. If they differ, nothing is
scored.

Only train labels are read, to fit. Validation labels are never read here, and the scores of
the validation rows come from unlabelled history and features. Validation only: the test period
is never touched and ``MULENET_OPEN_TEST`` is never needed.
"""

import json
from pathlib import Path

import lightgbm as lgb
import polars as pl

from mulenet.data import PARQUET_PATH, SPLIT_PATH, load_split, read_boundaries, scan_history
from mulenet.guards import check_split, refuse_li
from mulenet.model import KEPT_FEATURES, features_matrix
from mulenet.testrun import fit, freeze, training_windows

FEATURES_DIR = "data/features"
RESULTS_PATH = "reports/test_results.json"
MODEL_PATH = "data/alertpilot/second_seed0_validation_refit.txt"
ALERTS_PER_DAY = 100
MODEL_NAME = "second"
SEED = 0


class HashMismatch(RuntimeError):
    """The refitted model is not the frozen second model. Nothing is scored."""


def frozen_hash(results_path: str | Path = RESULTS_PATH) -> str:
    """The second model's seed-0 hash, as recorded by the pre-registered test run."""
    results = json.loads(Path(results_path).read_text(encoding="utf-8"))
    return results["models"][MODEL_NAME]["model_files"]["primary"]["seed_0"]["sha256"]


def read_features(split: str, features_dir: str | Path, split_path: str | Path) -> pl.DataFrame:
    """The committed v1 feature file of a split, checked against the split file's row count."""
    check_split(split)
    features = pl.read_parquet(refuse_li(Path(features_dir) / f"{split}.parquet"))
    expected = json.loads(Path(split_path).read_text(encoding="utf-8"))["splits"][split]["rows"]
    if features.height != expected:
        raise ValueError(f"The {split} feature file does not match the split file.")
    return features.select("tx_index", *KEPT_FEATURES)


def refit(
    parquet_path: str | Path,
    split_path: str | Path,
    features_dir: str | Path,
    model_path: str | Path,
) -> tuple[lgb.Booster, float, dict]:
    """Fit the second model on its frozen rows. Reads train labels only, to fit."""
    start, end = training_windows(split_path)[MODEL_NAME]
    fitting = (
        load_split("train", parquet_path, split_path)
        .filter((pl.col("timestamp") >= start) & (pl.col("timestamp") < end))
        .select("tx_index", "is_laundering")
        .collect()
    )
    table = fitting.join(
        read_features("train", features_dir, split_path), on="tx_index", how="inner", validate="1:1"
    ).sort("tx_index")
    if table.height != fitting.height:
        raise ValueError("The features do not cover the fitting rows.")
    booster, threshold = fit(table, SEED)
    frozen = freeze(booster, Path(model_path))
    return booster, threshold, {**frozen, "rows": table.height}


def top_alerts(scored: pl.DataFrame, per_day: int = ALERTS_PER_DAY) -> pl.DataFrame:
    """The ``per_day`` highest scores of each date, best first.

    Equal scores are ordered by ``tx_index``, ascending. ``rank`` starts at 1 each day.
    """
    return (
        scored.with_columns(pl.col("timestamp").dt.date().alias("day"))
        .sort(["day", "score", "tx_index"], descending=[False, True, False])
        .with_columns(pl.int_range(1, pl.len() + 1).over("day").alias("rank"))
        .filter(pl.col("rank") <= per_day)
    )


def score_validation(
    parquet_path: str | Path = PARQUET_PATH,
    split_path: str | Path = SPLIT_PATH,
    features_dir: str | Path = FEATURES_DIR,
    model_path: str | Path = MODEL_PATH,
    results_path: str | Path = RESULTS_PATH,
    per_day: int = ALERTS_PER_DAY,
) -> tuple[pl.DataFrame, dict]:
    """The top alerts of each validation day with their seven feature values, and the check.

    Raises ``HashMismatch`` before scoring anything if the refit is not the frozen model.
    """
    booster, threshold, fitted = refit(parquet_path, split_path, features_dir, model_path)
    expected = frozen_hash(results_path)
    check = {
        "model": MODEL_NAME,
        "seed": SEED,
        "expected_sha256": expected,
        "refit_sha256": fitted["sha256"],
        "match": fitted["sha256"] == expected,
        "fitting_rows": fitted["rows"],
        "threshold": threshold,
    }
    if not check["match"]:
        raise HashMismatch(
            f"The refit second model has SHA-256 {fitted['sha256']}, not the recorded "
            f"{expected}. Stop and tell the project owner."
        )
    t1, _ = read_boundaries(split_path)
    rows = (
        scan_history("validation", parquet_path, split_path)
        .filter(pl.col("timestamp") >= t1)
        .select("tx_index", "timestamp")
        .collect()
    )
    table = rows.join(
        read_features("validation", features_dir, split_path),
        on="tx_index",
        how="inner",
        validate="1:1",
    ).sort("tx_index")
    if table.height != rows.height:
        raise ValueError("The features do not cover the validation rows.")
    scores = booster.predict(features_matrix(table, KEPT_FEATURES))
    return top_alerts(table.with_columns(pl.Series("score", scores)), per_day), check
