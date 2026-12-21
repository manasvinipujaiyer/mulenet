"""The answer key for the validation alerts. Never given to the LLM.

For each alert in the written packs: its laundering label and, if it has one, its true pattern
type and attempt, from MuleNet's existing pattern membership for validation. The key is written to
``data/alertpilot/answer_key_validation.json`` (git-ignored). The committed
``reports/week15_answer_key.json`` holds counts only.

This is the only AlertPilot module that reads validation labels or the pattern file, and the
pack-building code does not import it. (``scoring`` reads train labels, to fit the model, and
the matching here reads train labels too, as the Week 9 membership does.) Validation only: it reads
no test-period transaction or label. Like v1, the pattern parser does read the timestamps of the
pattern file's lines at or after t2 and drops them, and the file is hashed as a whole.

Run from the repository root: ``uv run python -m mulenet.alertpilot.answer_key``
"""

import argparse
import json
import time
from pathlib import Path

import polars as pl

from mulenet.alertpilot.packs import PACKS_DIR
from mulenet.data import PARQUET_PATH, SPLIT_PATH, load_split
from mulenet.guards import refuse_li
from mulenet.patterns import build_patterns
from mulenet.runtime import peak_memory_mb, write_json

KEY_PATH = "data/alertpilot/answer_key_validation.json"
REPORT_PATH = "reports/week15_answer_key.json"
PATTERNS_PATH = "data/raw/HI-Small_Patterns.txt"
MEMORY_LIMIT_MIB = 4096


def read_alerts(packs_dir: str | Path) -> pl.DataFrame:
    """The alerts of the written packs: ``tx_index``, ``day`` and ``rank``."""
    rows = []
    for path in sorted(Path(packs_dir).glob("alert_*.json")):
        alert = json.loads(path.read_text(encoding="utf-8"))["alert"]
        rows.append({k: alert[k] for k in ("tx_index", "day", "rank")})
    if not rows:
        raise FileNotFoundError(f"No packs in {packs_dir}. Build them first.")
    return pl.DataFrame(rows)


def build_key(alerts: pl.DataFrame, labels: pl.DataFrame, membership: pl.DataFrame) -> pl.DataFrame:
    """Each alert with its label and, if any, its pattern type, attempt and the attempt's
    transaction numbers (train and validation rows only, as in ``membership``)."""
    if membership["tx_index"].is_duplicated().any():
        raise ValueError("A transaction belongs to more than one attempt.")
    attempts = membership.group_by("attempt_id").agg(attempt_tx_index=pl.col("tx_index").sort())
    key = (
        alerts.join(labels, on="tx_index", how="left", validate="1:1")
        .join(
            membership.select("tx_index", "pattern_type", "attempt_id"),
            on="tx_index",
            how="left",
            validate="1:1",
        )
        .join(attempts, on="attempt_id", how="left", validate="m:1")
        .sort("day", "rank")
    )
    if key["is_laundering"].is_null().any():
        raise ValueError("Some alerts are not validation transactions.")
    return key


def summarise(key: pl.DataFrame, seconds: float) -> dict:
    """Counts only: no transaction number, no account and no per-alert detail."""
    laundering = key.filter(pl.col("is_laundering"))
    peak = peak_memory_mb()
    return {
        "scope": "Counts only, for the validation alerts. The answer key itself is not committed.",
        "alerts": key.height,
        "laundering": laundering.height,
        "laundering_in_a_listed_pattern": laundering["pattern_type"].is_not_null().sum(),
        "laundering_in_no_listed_pattern": laundering["pattern_type"].is_null().sum(),
        "not_laundering_but_in_a_pattern": key.filter(
            ~pl.col("is_laundering") & pl.col("pattern_type").is_not_null()
        ).height,
        "by_day": {
            day: {"alerts": alerts, "laundering": int(found)}
            for day, alerts, found in key.group_by("day")
            .agg(pl.len(), pl.col("is_laundering").sum())
            .sort("day")
            .iter_rows()
        },
        "laundering_by_pattern_type": dict(
            sorted(
                (name, count)
                for name, count in laundering.filter(pl.col("pattern_type").is_not_null())
                .group_by("pattern_type")
                .len()
                .iter_rows()
            )
        ),
        "distinct_attempts": laundering["attempt_id"].drop_nulls().n_unique(),
        "run": {
            "total_seconds": round(seconds, 2),
            "peak_memory_mb": peak,
            "above_limit": peak > MEMORY_LIMIT_MIB,
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--packs-dir", default=PACKS_DIR)
    parser.add_argument("--key", default=KEY_PATH)
    parser.add_argument("--report", default=REPORT_PATH)
    args = parser.parse_args(argv)
    start = time.perf_counter()
    alerts = read_alerts(args.packs_dir)
    labels = (
        load_split("validation", PARQUET_PATH, SPLIT_PATH)
        .select("tx_index", "is_laundering")
        .collect()
    )
    _, membership = build_patterns(refuse_li(PATTERNS_PATH), PARQUET_PATH, SPLIT_PATH)
    key = build_key(alerts, labels, membership)
    write_json(args.key, {"split": "validation", "alerts": key.to_dicts()})
    write_json(args.report, summarise(key, time.perf_counter() - start))
    print(f"Written: {key.height} alerts in {args.key} and {args.report}")


if __name__ == "__main__":
    main()
