"""LightGBM on the Week 10 features: fixed settings, a train-chosen threshold, ablations.

Reads train and validation only. Labels are used to fit on train and to score on
validation. The method is described in ``docs/model.md``.

Run from the repository root: ``uv run python -m mulenet.model``
"""

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from mulenet.data import LABEL_COLUMN, PARQUET_PATH, SPLIT_PATH, load_split
from mulenet.features import FEATURE_COLUMNS
from mulenet.guards import check_split, refuse_li
from mulenet.runtime import peak_memory_mb, write_json

MEMORY_LIMIT_MB = 4096
SENDER_COLUMN = "from_account_key"
NUM_ROUNDS = 300
PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 100,
    "seed": 0,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 0
INTERVAL = (2.5, 97.5)
BUSY_PERCENTILE = 99
GROUPS = {
    "7-day": ["fan_in_7d", "fan_out_7d"],
    "round": ["is_round_100", "is_round_1000"],
}
# The seven features kept in Week 11: every feature outside the dropped round group.
KEPT_FEATURES = [c for c in FEATURE_COLUMNS if c not in GROUPS["round"]]
LIMITS = [
    "The bootstrap treats transactions as independent, though many belong to one "
    "laundering attempt. The intervals are too narrow.",
    "The bootstrap ignores fit-to-fit variation: each run is fitted once.",
    "Validation F1 is not comparable with the paper's test F1.",
    "The threshold is chosen on rows the model was fitted on.",
    "Removing rows in the busy-account check changes the base rate, so a change in F1 is "
    "not evidence about busy accounts.",
]


def load_table(
    split: str,
    features_dir: str | Path = "data/features",
    parquet_path: str | Path = PARQUET_PATH,
    split_path: str | Path = SPLIT_PATH,
) -> pl.DataFrame:
    """Features, label and sender key of one split's rows, in ``tx_index`` order.

    Only "train" and "validation" are allowed. The sender key is used to group rows,
    never as a model input.
    """
    check_split(split)
    if split not in ("train", "validation"):
        raise ValueError("Week 11 uses train and validation only.")
    labels = (
        load_split(split, parquet_path, split_path)
        .select("tx_index", SENDER_COLUMN, LABEL_COLUMN)
        .collect()
    )
    features = pl.read_parquet(refuse_li(Path(features_dir) / f"{split}.parquet"))
    table = features.join(labels, on="tx_index", how="inner", validate="1:1").sort("tx_index")
    expected = json.loads(Path(split_path).read_text(encoding="utf-8"))["splits"][split]["rows"]
    if not features.height == labels.height == table.height == expected:
        raise ValueError(f"The {split} rows do not match the split file or the feature file.")
    return table


def f1_from_counts(true_positive, flagged, positives):
    """``2TP / (2TP + FP + FN)``, which equals ``2TP / (flagged + positives)``; 0 if empty."""
    denominator = np.asarray(flagged) + np.asarray(positives)
    numerator = 2 * np.asarray(true_positive)
    return np.divide(numerator, denominator, out=np.zeros(denominator.shape), where=denominator > 0)


def metrics(labels: np.ndarray, flagged: np.ndarray, included: np.ndarray | None = None) -> dict:
    """Counts, precision, recall and minority-class F1 over the included rows."""
    positive = labels.astype(bool)
    keep = np.ones(len(labels), dtype=bool) if included is None else included
    tp = int((flagged & positive & keep).sum())
    fp = int((flagged & ~positive & keep).sum())
    fn = int((~flagged & positive & keep).sum())
    return {
        "rows": int(keep.sum()),
        "positives": tp + fn,
        "flagged": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": float(f1_from_counts(tp, tp + fp, tp + fn)),
    }


def best_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """The score that maximises F1 when rows scoring at least it are flagged.

    Candidates are the distinct scores. Equal F1: the highest score wins.
    """
    positive = labels.astype(bool)
    if not positive.any():
        raise ValueError("The training rows hold no positives, so no threshold exists.")
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    # Last index of each run of equal scores: flagging up to there flags the whole run.
    ends = np.flatnonzero(np.append(ranked[1:] != ranked[:-1], True))
    true_positive = np.cumsum(positive[order])[ends]
    f1 = f1_from_counts(true_positive, ends + 1, int(positive.sum()))
    # argmax returns the first maximum, which is the highest score.
    return float(ranked[ends[int(np.argmax(f1))]])


def features_matrix(table: pl.DataFrame, columns: list[str]) -> np.ndarray:
    """The chosen feature columns as floats, with missing values as NaN."""
    unknown = set(columns) - set(FEATURE_COLUMNS)
    if unknown:
        raise ValueError(f"Not model features: {sorted(unknown)}")
    return table.select([pl.col(c).cast(pl.Float64) for c in columns]).to_numpy()


def labels_array(table: pl.DataFrame) -> np.ndarray:
    return table[LABEL_COLUMN].cast(pl.Int8).to_numpy()


def run_model(train: pl.DataFrame, validation: pl.DataFrame, columns: list[str]) -> dict:
    """Fit on train, choose the threshold on train, apply it to validation.

    Validation labels are used only to compute the reported scores, after the
    threshold is fixed.
    """
    x_train, y_train = features_matrix(train, columns), labels_array(train)
    booster = lgb.train(
        PARAMS,
        lgb.Dataset(x_train, label=y_train, feature_name=list(columns)),
        num_boost_round=NUM_ROUNDS,
    )
    train_scores = booster.predict(x_train)
    threshold = best_threshold(train_scores, y_train)
    validation_scores = booster.predict(features_matrix(validation, columns))
    flagged = validation_scores >= threshold
    return {
        "features": list(columns),
        "trees": booster.num_trees(),
        "threshold": threshold,
        "train": metrics(y_train, train_scores >= threshold),
        "validation": metrics(labels_array(validation), flagged),
        "validation_flagged": flagged,
    }


def bootstrap_f1(
    labels: np.ndarray,
    runs: dict[str, tuple[np.ndarray, np.ndarray]],
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, np.ndarray]:
    """F1 of every run on each resample of the validation rows.

    ``runs`` maps a name to ``(flagged, included)``, both over all validation rows. The
    draws come from one generator seeded with ``seed``, so every run sees the same
    resamples. A drawn row that is not included for a run is ignored by that run.
    Predictions are fixed: nothing is refitted.
    """
    count = len(labels)
    positive = labels.astype(bool)
    columns = []
    for flagged, included in runs.values():
        columns += [flagged & positive & included, flagged & included, positive & included]
    matrix = np.stack(columns, axis=1).astype(np.int8)
    rng = np.random.default_rng(seed)
    sums = np.empty((resamples, matrix.shape[1]), dtype=np.int64)
    for draw in range(resamples):
        sums[draw] = matrix[rng.integers(0, count, size=count)].sum(axis=0, dtype=np.int64)
    return {
        name: f1_from_counts(sums[:, 3 * k], sums[:, 3 * k + 1], sums[:, 3 * k + 2])
        for k, name in enumerate(runs)
    }


def compare(first: str, second: str, draws: dict[str, np.ndarray], f1: dict[str, float]) -> dict:
    """F1 of ``first`` minus F1 of ``second``, with the 95% bootstrap interval."""
    difference = draws[first] - draws[second]
    low, high = np.percentile(difference, INTERVAL)
    return {
        "first": first,
        "second": second,
        "f1_difference": f1[first] - f1[second],
        "ci95": [float(low), float(high)],
    }


def keep_group(gain: float, lower_bound: float) -> bool:
    """Kept only if the gain is positive and its interval excludes zero (lower bound > 0)."""
    return gain > 0 and lower_bound > 0


def busy_senders(train: pl.DataFrame) -> tuple[pl.Series, float]:
    """Train senders whose largest ``fan_out_7d`` is at or above the 99th percentile.

    The percentile is taken over each sender's maximum, on train rows only.
    """
    peaks = train.group_by(SENDER_COLUMN).agg(pl.col("fan_out_7d").max().alias("peak"))
    cutoff = float(np.percentile(peaks["peak"].to_numpy(), BUSY_PERCENTILE))
    return peaks.filter(pl.col("peak") >= cutoff)[SENDER_COLUMN], cutoff


def removal_counts(table: pl.DataFrame, busy_mask: np.ndarray) -> dict:
    labels = labels_array(table)
    return {
        "rows_before": table.height,
        "rows_removed": int(busy_mask.sum()),
        "laundering_removed": int(labels[busy_mask].sum()),
    }


def run_ablations(
    train: pl.DataFrame, validation: pl.DataFrame, resamples: int = BOOTSTRAP_RESAMPLES
) -> dict:
    """Baseline, the two group ablations and the busy-account check, with the keep rule."""
    constant = [c for c in FEATURE_COLUMNS if train[c].n_unique() <= 1]
    specs = {
        "baseline": list(FEATURE_COLUMNS),
        "without_7day": [c for c in FEATURE_COLUMNS if c not in GROUPS["7-day"]],
        "without_round": [c for c in FEATURE_COLUMNS if c not in GROUPS["round"]],
    }
    runs = {name: run_model(train, validation, columns) for name, columns in specs.items()}
    everyone = np.ones(validation.height, dtype=bool)
    inputs = {name: (run["validation_flagged"], everyone) for name, run in runs.items()}

    busy, cutoff = busy_senders(train)
    train_busy = train[SENDER_COLUMN].is_in(busy.implode()).to_numpy()
    validation_busy = validation[SENDER_COLUMN].is_in(busy.implode()).to_numpy()
    kept_train = train.filter(pl.Series(~train_busy))
    kept_validation = validation.filter(pl.Series(~validation_busy))
    removed = run_model(kept_train, kept_validation, specs["baseline"])
    full_flagged = np.zeros(validation.height, dtype=bool)
    full_flagged[~validation_busy] = removed["validation_flagged"]
    runs["busy_removed"] = removed
    inputs["busy_removed"] = (full_flagged, ~validation_busy)

    labels = labels_array(validation)
    f1 = {name: metrics(labels, *inputs[name])["f1"] for name in inputs}
    draws = bootstrap_f1(labels, inputs, resamples)

    comparisons, groups = {}, {}
    dropped = set(constant)
    for group, without in (("7-day", "without_7day"), ("round", "without_round")):
        comparison = compare("baseline", without, draws, f1)
        keep = keep_group(comparison["f1_difference"], comparison["ci95"][0])
        comparisons[without] = comparison
        groups[group] = {
            "features": GROUPS[group],
            "gain": comparison["f1_difference"],
            "ci95": comparison["ci95"],
            "kept": keep,
        }
        if not keep:
            dropped.update(GROUPS[group])
    comparisons["busy_removed"] = compare("busy_removed", "baseline", draws, f1)

    for run in runs.values():
        del run["validation_flagged"]
    return {
        "rows": {
            name: {
                "rows": table.height,
                "laundering": int(labels_array(table).sum()),
            }
            for name, table in (("train", train), ("validation", validation))
        },
        "constant_on_train": constant,
        "runs": runs,
        "comparisons": comparisons,
        "groups": groups,
        "keep_decision_used_validation_labels": True,
        "kept_features": [c for c in FEATURE_COLUMNS if c not in dropped],
        "dropped_features": [c for c in FEATURE_COLUMNS if c in dropped],
        "busy_accounts": {
            "rule": f"train senders whose maximum fan_out_7d is at or above the "
            f"{BUSY_PERCENTILE}th percentile of that maximum over train senders",
            "cutoff": cutoff,
            "senders": len(busy),
            "train": removal_counts(train, train_busy),
            "validation": removal_counts(validation, validation_busy),
            "note": "Removing rows changes the base rate. Only the within-run comparison "
            "means anything. A drop is not evidence about busy accounts. No decision "
            "is taken from this check.",
        },
    }


def build_report(
    features_dir: str | Path = "data/features",
    parquet_path: str | Path = PARQUET_PATH,
    split_path: str | Path = SPLIT_PATH,
) -> dict:
    start = time.perf_counter()
    train = load_table("train", features_dir, parquet_path, split_path)
    validation = load_table("validation", features_dir, parquet_path, split_path)
    result = run_ablations(train, validation)
    return {
        "scope": "Train and validation only. No test-period row is read.",
        "method": "docs/model.md",
        "model": {"rounds": NUM_ROUNDS, **{k: v for k, v in PARAMS.items() if k != "verbose"}},
        "threshold_rule": "Maximise train F1 over distinct train scores (highest on ties); "
        "flag score >= threshold; applied unchanged to validation.",
        "bootstrap": {
            "resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
            "interval": "2.5th to 97.5th percentile of the F1 difference",
        },
        **result,
        "limits": LIMITS,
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
    parser.add_argument("--report", default="reports/week11_ablation.json")
    args = parser.parse_args(argv)

    report = build_report(args.features_dir, args.parquet, args.split)
    write_json(args.report, report)
    print(json.dumps(report, indent=2))
    if report["run"]["peak_memory_mb"] > MEMORY_LIMIT_MB:
        print(f"WARNING: peak memory is above {MEMORY_LIMIT_MB} MB. Stop and report this.")


if __name__ == "__main__":
    main()
