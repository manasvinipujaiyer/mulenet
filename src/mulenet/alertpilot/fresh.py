"""Week 18: evidence packs for the validation alerts ranked 101-200 on each day.

These alerts have not been looked at. The second model, its ranking and tie rule and the pack code
are those of ``packs``; only the ranks differ. Before anything is written, ranks 1-100 of the same
ranking must be exactly the development alerts, so the two sets cannot overlap. No label is read,
apart from the train labels the model is refitted on, and the report holds counts only.

Run from the repository root: ``uv run python -m mulenet.alertpilot.fresh``
"""

import argparse
import sys
import time
from pathlib import Path

import polars as pl

from mulenet.alertpilot.packs import (
    FIELDS,
    PACKS_DIR,
    build_packs,
    load_history,
    summarise,
    write_packs,
)
from mulenet.alertpilot.scoring import (
    FEATURES_DIR,
    MODEL_PATH,
    RESULTS_PATH,
    HashMismatch,
    score_validation,
)
from mulenet.data import PARQUET_PATH, SPLIT_PATH, read_boundaries, scan_history
from mulenet.runtime import write_json

FRESH_DIR = "data/alertpilot/packs_fresh"
REPORT_PATH = "reports/week18_fresh_packs.json"
FIRST_RANK, LAST_RANK = 101, 200


def fresh_alerts(ranked: pl.DataFrame, development: set[int]) -> pl.DataFrame:
    """The alerts ranked 101-200, after checking that ranks 1-100 are the development set."""
    seen = set(ranked.filter(pl.col("rank") < FIRST_RANK)["tx_index"].to_list())
    if seen != development:
        raise ValueError("Ranks 1-100 are not the development alerts. Nothing is written.")
    return ranked.filter(pl.col("rank").is_between(FIRST_RANK, LAST_RANK))


def development_alerts(packs_dir: str | Path) -> set[int]:
    return {int(p.stem.removeprefix("alert_")) for p in Path(packs_dir).glob("alert_*.json")}


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    if any(Path(FRESH_DIR).glob("alert_*.json")):
        raise FileExistsError(f"{FRESH_DIR} holds packs. The fresh packs are built once.")
    start = time.perf_counter()
    try:
        ranked, check = score_validation(
            PARQUET_PATH, SPLIT_PATH, FEATURES_DIR, MODEL_PATH, RESULTS_PATH, per_day=LAST_RANK
        )
    except HashMismatch as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from None
    development = development_alerts(PACKS_DIR)
    alerts = fresh_alerts(ranked, development)
    _, t2 = read_boundaries(SPLIT_PATH)
    history = load_history(
        scan_history("validation", PARQUET_PATH, SPLIT_PATH).select(FIELDS), alerts
    )
    packs = build_packs(alerts, history, t2, check["refit_sha256"])
    write_packs(packs, FRESH_DIR)
    report = {
        **summarise(packs, check, time.perf_counter() - start),
        "ranks": f"{FIRST_RANK}-{LAST_RANK} of each day",
        "shared_with_development_set": len(set(alerts["tx_index"].to_list()) & development),
        "limit": "These alerts score lower than the development alerts, so they are expected to "
        "hold fewer laundering cases.",
    }
    write_json(REPORT_PATH, report)
    print(f"Written: {report['packs']} packs in {FRESH_DIR} and {REPORT_PATH}")


if __name__ == "__main__":
    main()
