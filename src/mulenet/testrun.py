"""Fit, freeze and score the pre-registered models.

The rules are in ``docs/preregistration.md``. Two modes:

- ``--dry-run`` scores validation with the second model, to show the code runs end to end.
- Without it, the test run. It needs ``MULENET_OPEN_TEST=1`` and a clean working tree.

A dry run's report leaves out the crossing split of time to detection, so no committed
report says how many attempts cross the period's edge before the results are written.

Run from the repository root: ``uv run python -m mulenet.testrun --dry-run``
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import traceback
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from mulenet import measures
from mulenet.data import PARQUET_PATH, SPLIT_PATH, load_split, read_boundaries, scan_history
from mulenet.features import FEATURE_COLUMNS, INPUT_COLUMNS, compute_features, misaligned_rows
from mulenet.guards import check_split, refuse_li
from mulenet.model import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    INTERVAL,
    KEPT_FEATURES,
    LABEL_COLUMN,
    NUM_ROUNDS,
    PARAMS,
    best_threshold,
    bootstrap_f1,
    features_matrix,
    labels_array,
    metrics,
)
from mulenet.patterns import CURRENCY_COLUMNS, MATCH_COLUMNS, candidate_matches, parse_patterns
from mulenet.runtime import peak_memory_mb, sha256_file, write_json

SEEDS = (0, 1, 2, 3, 4)
MEMORY_LIMIT_MB = 4096
MEMORY_REPORT_MB = 3072
PATTERNS_PATH = "data/raw/HI-Small_Patterns.txt"
RESULTS_PATH = "reports/test_results.json"
CORRECTED_PATH = "reports/test_results_corrected.json"
DRY_RUN_PATH = "reports/week13_dryrun.json"
MODELS_DIR = "models"
PREREGISTRATION = "docs/preregistration.md"
CODE_COMMIT = re.compile(r"\*\*Code commit:\*\*\s*`?([0-9a-f]{7,40})\b")
# What must be unchanged between the pre-registered code commit and the run.
CODE_PATHS = (
    "src",
    "tests",
    ".github",
    "splits",
    "data_sources.json",
    "pyproject.toml",
    "uv.lock",
    ".python-version",
    "docs/model.md",
    "docs/features.md",
    "docs/evaluation_plan.md",
)
SPLIT_ORDER = ("train", "validation", "test")


RUN_LOG = "## Run log"
CRASH_ENTRY = re.compile(r"### Attempt 1 \(crashed\)\n((?:- .*\n?)+)")
RERUN_ENTRY = "### Re-run after crash"


class Refused(RuntimeError):
    """A precondition of the test run is not met. Raised before any data is read."""


class CountMismatch(ValueError):
    """The period's counts differ from the split file. Its message may be shown: the
    expected counts are public and the pre-registration allows the observed ones."""


def check_counts(split_path, split: str, rows: int, laundering: int) -> None:
    expected = json.loads(Path(split_path).read_text(encoding="utf-8"))["splits"][split]
    if (rows, laundering) != (expected["rows"], expected["laundering"]):
        raise CountMismatch(
            f"The {split} period has {rows} rows and {laundering} laundering transactions; "
            f"the split file has {expected['rows']} and {expected['laundering']}."
        )


def first_attempt_commit(preregistration: str) -> str:
    """The commit of the crashed first attempt, from a complete run-log entry."""
    if RUN_LOG not in preregistration:
        raise Refused("The pre-registration has no run log.")
    log = preregistration.split(RUN_LOG, 1)[1]
    if RERUN_ENTRY in log:
        raise Refused("The run log already has a re-run after a crash.")
    entry = CRASH_ENTRY.search(log)
    found = (
        re.findall(
            r"^- (Commit|Failure|Cause|Fix|Leftover temporary file): (\S.*)$", entry[1], re.M
        )
        if entry
        else []
    )
    fields = dict(found)
    if len(fields) != len(found):
        raise Refused("A field of the run log entry is given twice.")
    if set(fields) != {"Commit", "Failure", "Cause", "Fix", "Leftover temporary file"}:
        raise Refused(
            "The run log needs an entry with the commit, failure, cause, fix and "
            "whether a temporary file was left over."
        )
    if fields["Leftover temporary file"].strip().lower() not in ("yes", "no"):
        raise Refused("The run log's leftover temporary file line must be yes or no.")
    commit = re.fullmatch(r"`?([0-9a-f]{7,40})`?", fields["Commit"].strip())
    if not commit:
        raise Refused("The run log entry does not name the first attempt's commit.")
    return commit[1]


def git(*args: str) -> str:
    done = subprocess.run(["git", *args], check=True, capture_output=True, text=True)
    return done.stdout.strip()


def write_once(path: str | Path, data: dict) -> None:
    """Write the whole file in one step, and never over an existing one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".tmp")
    try:
        partial.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        # A hard link fails if the target exists, unlike a rename.
        os.link(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def load_rows(split: str, parquet_path, split_path) -> pl.DataFrame:
    """Every transaction up to the end of ``split``, with features, in ``tx_index`` order."""
    names = SPLIT_ORDER[: SPLIT_ORDER.index(split) + 1]
    return (
        pl.concat(
            [
                load_split(name, parquet_path, split_path).select(
                    "tx_index", "timestamp", "from_account_key", "to_account_key", LABEL_COLUMN
                )
                for name in names
            ]
        )
        .collect()
        .sort("tx_index")
    )


def with_features(rows: pl.DataFrame, history: pl.DataFrame, strict_minute: bool) -> pl.DataFrame:
    features = compute_features(history, strict_minute)
    table = rows.join(features, on="tx_index", how="inner", validate="1:1").sort("tx_index")
    if table.height != rows.height:
        raise ValueError("The features do not cover the rows.")
    return table.drop([c for c in FEATURE_COLUMNS if c not in KEPT_FEATURES])


def fit(table: pl.DataFrame, seed: int) -> tuple[lgb.Booster, float]:
    """A model and its threshold, both from the given fitting rows only."""
    x, y = features_matrix(table, KEPT_FEATURES), labels_array(table)
    booster = lgb.train(
        {**PARAMS, "seed": seed},
        lgb.Dataset(x, label=y, feature_name=list(KEPT_FEATURES)),
        num_boost_round=NUM_ROUNDS,
    )
    return booster, best_threshold(booster.predict(x), y)


def freeze(booster: lgb.Booster, path: Path, exclusive: bool = False) -> dict:
    """Save a model and hash it. ``exclusive`` refuses to replace an existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        # O_EXCL creates the file or fails in one step, so an existing model is never replaced.
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    booster.save_model(path)
    return {"file": path.name, "sha256": sha256_file(path)}


def next_attempt_dir(root: str | Path = MODELS_DIR) -> Path:
    """The folder of this attempt's models: ``attempt-<n>``, after any earlier ones."""
    taken = [
        int(m[1])
        for d in Path(root).glob("attempt-*")
        if (m := re.fullmatch(r"attempt-(\d+)", d.name))
    ]
    return Path(root) / f"attempt-{max(taken, default=0) + 1}"


def training_windows(split_path) -> dict[str, tuple[datetime, datetime]]:
    """1 September is history only, for both models."""
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    t1, t2 = read_boundaries(split_path)
    first = datetime.fromisoformat(split["anchor"]) + timedelta(days=1)
    return {"headline": (first, t2), "second": (first, t1)}


def match_patterns(patterns_path, split: str, parquet_path, split_path, t2) -> tuple:
    """Parsed pattern rows, exact matches and the number of candidates of each row."""
    pattern = parse_patterns(patterns_path, t2, include_test=split == "test")
    # A type outside the list would be missing from every row of the recall table.
    if not set(pattern["pattern_type"]) <= set(measures.PATTERN_TYPES):
        raise ValueError("The pattern file holds a type that is not pre-registered.")
    names = SPLIT_ORDER[: SPLIT_ORDER.index(split) + 1]
    transactions = (
        pl.concat([load_split(name, parquet_path, split_path) for name in names])
        .select("tx_index", *MATCH_COLUMNS, LABEL_COLUMN)
        .with_columns(pl.col(*CURRENCY_COLUMNS).cast(pl.String))
    )
    found = candidate_matches(pattern, transactions)
    counts = found.group_by("row_id").len()
    exact = found.join(counts.filter(pl.col("len") == 1), on="row_id", how="semi")
    return pattern, exact.select("row_id", "tx_index"), counts


def pattern_counts(pattern: pl.DataFrame, counts: pl.DataFrame, start: datetime) -> dict:
    """Rows and attempts of the evaluated period, and the rows left out of membership."""
    rows = pattern.filter(pl.col("timestamp") >= start)
    return {
        "rows_kept": rows.height,
        "attempts_kept": rows["attempt_id"].n_unique(),
        "rows_matching_no_transaction": rows.join(counts, on="row_id", how="anti").height,
        "rows_matching_more_than_one": rows.join(
            counts.filter(pl.col("len") > 1), on="row_id", how="semi"
        ).height,
    }


def evaluate(
    split: str,
    model_names: tuple[str, ...],
    parquet_path: str | Path = PARQUET_PATH,
    split_path: str | Path = SPLIT_PATH,
    patterns_path: str | Path = PATTERNS_PATH,
    models_dir: str | Path = MODELS_DIR,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict:
    """Every pre-registered measure, with ``split`` as the evaluated period. Prints nothing."""
    check_split(split)
    if split == "train":
        raise ValueError("The evaluated period is validation or test.")
    t1, t2 = read_boundaries(split_path)
    start, end = (t1, t2) if split == "validation" else (t2, None)
    windows = training_windows(split_path)
    if any(windows[name][1] > start for name in model_names):
        raise ValueError("A model's training rows overlap the evaluated period.")

    pattern, matches, candidates = match_patterns(
        patterns_path, split, parquet_path, split_path, t2
    )
    history = scan_history(split, parquet_path, split_path).select(INPUT_COLUMNS).collect()
    rows = load_rows(split, parquet_path, split_path)
    inside = pl.col("timestamp") >= start
    if end is not None:
        inside &= pl.col("timestamp") < end
    # Strict-minute features are undefined off a whole minute. Nothing is rounded: the
    # strict-minute time to detection is left out and everything else goes ahead.
    off_minute = misaligned_rows(rows.filter(inside)["timestamp"])
    primary = with_features(rows, history, strict_minute=False)
    strict = None if off_minute else with_features(rows, history, strict_minute=True)
    del history, rows

    period = primary.filter(inside)
    labels = labels_array(period)
    check_counts(split_path, split, period.height, int(labels.sum()))
    x = features_matrix(period, KEPT_FEATURES)
    x_strict = None if strict is None else features_matrix(strict.filter(inside), KEPT_FEATURES)
    membership = matches.join(pattern.select("row_id", "pattern_type"), on="row_id", how="inner")

    results, flags = {}, {}
    for name in model_names:
        low, high = windows[name]
        fitting_rows = (pl.col("timestamp") >= low) & (pl.col("timestamp") < high)
        fitting = primary.filter(fitting_rows)
        seed_f1, hashes, exclusive = [], {"primary": {}}, split == "test"
        for seed in SEEDS:
            booster, threshold = fit(fitting, seed)
            scores = booster.predict(x)
            flagged = scores >= threshold
            seed_f1.append(metrics(labels, flagged)["f1"])
            # Every fitted model is saved and hashed, not only the pre-registered seed 0.
            hashes["primary"][f"seed_{seed}"] = freeze(
                booster, Path(models_dir) / f"{split}_{name}_seed{seed}.txt", exclusive
            )
            if seed == 0:
                main_threshold, main_scores, flags[name] = threshold, scores, flagged

        strict_threshold, versions = None, [("primary", flags[name])]
        if strict is not None:
            booster, strict_threshold = fit(strict.filter(fitting_rows), 0)
            hashes["strict_minute"] = freeze(
                booster, Path(models_dir) / f"{split}_{name}_strict.txt", exclusive
            )
            versions.append(("strict_minute", booster.predict(x_strict) >= strict_threshold))

        scored = period.select(
            "tx_index", "timestamp", "from_account_key", "to_account_key"
        ).with_columns(
            pl.Series("label", labels),
            pl.Series("score", main_scores),
            pl.Series("flagged", flags[name]),
        )
        detection = {
            version: measures.time_to_detection(
                pattern, matches, scored.select("tx_index").filter(pl.Series(mask)), start, end
            )
            for version, mask in versions
        }
        if split == "validation":
            # Splitting attempts by crossing would show how many continue past t2.
            detection = {
                version: {
                    "all_attempts": value["with_crossing"],
                    "attempts_without_matched_transaction": value[
                        "attempts_without_matched_transaction"
                    ],
                }
                for version, value in detection.items()
            }
        if strict is None:
            detection["strict_minute"] = {
                "time_to_detection": "not computed",
                "non_whole_minute_rows": off_minute,
            }
        results[name] = {
            "training_rows": {
                "from": low.isoformat(),
                "before": high.isoformat(),
                "rows": fitting.height,
            },
            "threshold": main_threshold,
            "strict_minute_threshold": strict_threshold,
            "model_files": hashes,
            "classification": metrics(labels, flags[name]),
            "seed_f1": measures.seed_spread(seed_f1),
            "alerts": measures.alert_budget(scored, measures.alert_periods(start, end)),
            "mule_ranking": measures.mule_ranking(scored),
            "time_to_detection": detection,
            "pattern_recall": measures.pattern_recall(scored, membership),
        }

    everyone = np.ones(len(labels), dtype=bool)
    draws = bootstrap_f1(labels, {name: (flags[name], everyone) for name in model_names}, resamples)
    for name in model_names:
        low, high = np.percentile(draws[name], INTERVAL)
        results[name]["bootstrap_f1_ci95"] = [float(low), float(high)]

    return {
        "evaluated_period": split,
        "transactions": period.height,
        "laundering": int(labels.sum()),
        "features": KEPT_FEATURES,
        "model": {"rounds": NUM_ROUNDS, **{k: v for k, v in PARAMS.items() if k != "verbose"}},
        "bootstrap": {"resamples": resamples, "seed": BOOTSTRAP_SEED},
        "patterns": pattern_counts(pattern, candidates, start),
        "models": results,
    }


def memory_report() -> dict:
    peak = peak_memory_mb()
    return {
        "peak_memory_mb": peak,
        "above_report_threshold": peak > MEMORY_REPORT_MB,
        "above_limit": peak > MEMORY_LIMIT_MB,
    }


def check_preconditions(
    output: Path, corrects: str | None, changes: str | None, rerun: bool = False
) -> dict:
    """Refuse the test run unless everything is in order. Returns the commit hashes."""
    check_split("test")
    if git("status", "--porcelain"):
        raise Refused("The working tree is not clean.")
    for result in {Path(RESULTS_PATH), output}:
        if result.with_name(result.name + ".tmp").exists():
            raise Refused("A temporary result file is left over. Delete it unread and log it.")
    if Path(MODELS_DIR, "attempt-3").exists():
        raise Refused("Three attempts have been made. Ask the project owner.")
    if not corrects and not rerun and any(Path(MODELS_DIR).glob("attempt-*")):
        raise Refused("An earlier attempt exists. Log it in the run log and re-run, or ask.")
    text = Path(PREREGISTRATION).read_text(encoding="utf-8")
    if corrects:
        # The original run is attempt 1, or attempt 2 after a logged crash. A further folder is
        # a corrected run that crashed, and that is never retried (clarification 20).
        log = text.partition(RUN_LOG)[2]
        allowed = 2 if RERUN_ENTRY in log and CRASH_ENTRY.search(log) else 1
        if len(list(Path(MODELS_DIR).glob("attempt-*"))) > allowed:
            raise Refused(
                "There are more attempt folders than the Run log accounts for, for example a "
                "crashed corrected run, which is not retried. Ask the project owner."
            )
    if not corrects and not rerun and re.search(r"^### (Attempt|Re-run)", text, re.M):
        raise Refused("The run log records an earlier attempt. Use --rerun-after-crash or ask.")
    named = CODE_COMMIT.search(text)
    if not named:
        raise Refused("The pre-registration does not yet name the code commit.")
    if rerun and (corrects or changes):
        raise Refused("A re-run after a crash is not a corrected run.")
    try:
        git("cat-file", "-e", f"{named[1]}^{{commit}}")
        # A corrected run or a re-run changes code by design, so only an ordinary run is held to it.
        changed = (
            git("diff", "--name-only", named[1], "HEAD", "--", *CODE_PATHS)
            if not corrects and not rerun
            else ""
        )
    except subprocess.CalledProcessError:
        raise Refused("The pre-registered code commit is not in this history.") from None
    if changed:
        raise Refused("The code differs from the pre-registered code commit.")
    if bool(corrects) != bool(changes):
        raise Refused("A corrected run needs both --corrects and --changes.")
    if corrects and not Path(RESULTS_PATH).exists():
        raise Refused("There is no original result to correct.")
    if rerun and Path(RESULTS_PATH).exists():
        raise Refused("A re-run after a crash needs that no result was written.")
    first = first_attempt_commit(text) if rerun else None
    if rerun and len(list(Path(MODELS_DIR).glob("attempt-*"))) != 1:
        # Exactly the crashed first attempt. A crashed re-run is not retried (clarification 21).
        raise Refused("A re-run follows exactly one crashed attempt. Ask the project owner.")
    if first:
        try:
            git("merge-base", "--is-ancestor", first, "HEAD")
        except subprocess.CalledProcessError:
            raise Refused("The first attempt's commit is not in this history.") from None
    if output.exists():
        raise Refused(f"{output} already exists and is never overwritten.")
    check_pattern_file()
    check_windows("test", ("headline", "second"))
    # A corrected run's code differs by design, so it names its own commit.
    commits = {"code_commit": named[1], "run_commit": git("rev-parse", "HEAD")}
    return {**commits, "first_attempt_commit": first} if first else commits


def check_windows(split: str, model_names: tuple[str, ...], split_path=SPLIT_PATH) -> None:
    """Refuse a model whose training rows reach the evaluated period. Reads the split file only."""
    t1, t2 = read_boundaries(split_path)
    start = t1 if split == "validation" else t2
    windows = training_windows(split_path)
    if any(windows[name][1] > start for name in model_names):
        raise Refused("A model's training rows overlap the evaluated period.")


def check_pattern_file() -> None:
    """Refuse a pattern file that is not the one in data_sources.json.

    It reads no test-period row, so it runs before the attempt's folder is made.
    """
    sources = json.loads(Path("data_sources.json").read_text(encoding="utf-8"))["files"]
    expected = {f["name"]: f["sha256"] for f in sources}
    patterns = refuse_li(PATTERNS_PATH)
    if sha256_file(patterns) != expected.get(patterns.name):
        raise Refused("The pattern file does not match data_sources.json.")


def run(
    output: Path,
    header: dict,
    split: str,
    model_names: tuple[str, ...],
    write,
    models_dir: str | Path = MODELS_DIR,
) -> None:
    start = time.perf_counter()
    result = evaluate(split, model_names, models_dir=models_dir)
    report = {
        **header,
        **result,
        "run": {"total_seconds": round(time.perf_counter() - start, 2), **memory_report()},
    }
    write(output, report)


def quietly(action) -> None:
    """Run ``action`` with all output discarded; if it fails, show only where.

    An exception's message could hold a test-period count, and native libraries write
    straight to the file descriptors, so both are redirected while it runs.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    sink = os.open(os.devnull, os.O_WRONLY)
    failure = None
    try:
        os.dup2(sink, 1)
        os.dup2(sink, 2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            action()
    except BaseException as error:
        # These messages hold no test-period count, or only the one clarification 5 allows.
        shown = str(error) if isinstance(error, CountMismatch | Refused) else ""
        failure = type(error).__name__, traceback.extract_tb(error.__traceback__), shown
    finally:
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        for descriptor in (*saved, sink):
            os.close(descriptor)
    if failure:
        print(f"FAILED: {failure[0]}", file=sys.stderr)
        if failure[2]:
            print(failure[2], file=sys.stderr)
        for frame in failure[1]:
            print(f"  {frame.filename}:{frame.lineno} in {frame.name}", file=sys.stderr)
        raise SystemExit(1)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="score validation only")
    parser.add_argument("--corrects", help="the bug a corrected run fixes")
    parser.add_argument("--changes", help="what the fix changed")
    parser.add_argument(
        "--rerun-after-crash", action="store_true", help="the one re-run after a crash"
    )
    args = parser.parse_args(argv)
    if sum([args.dry_run, bool(args.corrects or args.changes), args.rerun_after_crash]) > 1:
        parser.error("Choose one of --dry-run, --corrects with --changes, --rerun-after-crash.")

    if args.dry_run:
        output = Path(DRY_RUN_PATH)
        header = {
            "purpose": "Dry run on validation. No decision is taken from it.",
            "commit": git("rev-parse", "HEAD"),
            "working_tree_clean": not git("status", "--porcelain"),
        }
        # Not an attempt folder: a dry run is not an attempt.
        run(output, header, "validation", ("second",), write_json, Path(MODELS_DIR) / "dry-run")
        print(f"Written: {output}")
        return

    output = Path(CORRECTED_PATH if args.corrects else RESULTS_PATH)
    header = check_preconditions(output, args.corrects, args.changes, args.rerun_after_crash)
    if args.corrects:
        header["label"] = f"run after the test period was opened, to fix {args.corrects}"
        header["changes"] = args.changes
    # Each attempt keeps its models in its own folder, and nothing is overwritten.
    models_dir = next_attempt_dir()
    header["models_dir"] = str(models_dir)
    # Every check that reads no test-period data has passed. From here a failure is an
    # attempt, so the folder is made before any test-period row is read.
    models_dir.mkdir(parents=True)
    quietly(lambda: run(output, header, "test", ("headline", "second"), write_once, models_dir))
    print(f"Written: {output}")


if __name__ == "__main__":
    main()
