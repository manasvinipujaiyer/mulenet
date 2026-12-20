"""The pre-registered measures, as pure functions of scored rows.

Definitions are in ``docs/preregistration.md`` and ``docs/evaluation_plan.md``. Nothing
here reads a file or prints.
"""

from datetime import datetime, timedelta
from statistics import median

import numpy as np
import polars as pl

ALERT_BUDGET = 100
TOP_ACCOUNTS = 100
PATTERN_TYPES = [
    "BIPARTITE",
    "CYCLE",
    "FAN-IN",
    "FAN-OUT",
    "GATHER-SCATTER",
    "RANDOM",
    "SCATTER-GATHER",
    "STACK",
]


def ratio(part: int, whole: int) -> float:
    """``part / whole``, and 0 when ``whole`` is 0, as for precision and recall elsewhere."""
    return part / whole if whole else 0.0


def alert_periods(start: datetime, end: datetime | None) -> dict[str, tuple]:
    """The first two dates of the evaluated period, and all later dates pooled."""
    first, second = start + timedelta(days=1), start + timedelta(days=2)
    periods = {str(start.date()): (start, first), str(first.date()): (first, second)}
    if end is None or end > second:
        periods["later dates"] = (second, end)
    return periods


def alert_budget(rows: pl.DataFrame, periods: dict[str, tuple], budget: int = ALERT_BUDGET) -> dict:
    """Precision, recall and catches among the top-scoring rows of each period.

    ``rows`` holds ``tx_index``, ``timestamp``, ``score`` and ``label``. Equal scores are
    ordered by ``tx_index``. A period with fewer rows than the budget has all as alerts.
    """
    result = {}
    for name, (low, high) in periods.items():
        inside = pl.col("timestamp") >= low
        if high is not None:
            inside &= pl.col("timestamp") < high
        period = rows.filter(inside)
        alerts = period.sort(["score", "tx_index"], descending=[True, False]).head(budget)
        caught = int(alerts["label"].sum())
        laundering = int(period["label"].sum())
        result[name] = {
            "transactions": period.height,
            "laundering": laundering,
            "alerts": alerts.height,
            "caught": caught,
            "precision": ratio(caught, alerts.height),
            "recall": ratio(caught, laundering),
        }
    return result


def mule_ranking(rows: pl.DataFrame, top: int = TOP_ACCOUNTS) -> dict:
    """Precision among the accounts with the highest score as sender.

    ``rows`` holds ``from_account_key``, ``to_account_key``, ``score`` and ``label``.
    Equal scores are ordered by account key.
    """
    ranked = (
        rows.group_by("from_account_key")
        .agg(pl.col("score").max())
        .sort(["score", "from_account_key"], descending=[True, False])
    )
    chosen = ranked.head(top)["from_account_key"]
    laundering = rows.filter(pl.col("label") == 1)
    mules = pl.concat(
        [laundering["from_account_key"], laundering["to_account_key"].rename("from_account_key")]
    ).unique()
    true_mules = int(chosen.is_in(mules.implode()).sum())
    return {
        "sender_accounts": ranked.height,
        "ranked": len(chosen),
        "true_mules": true_mules,
        "precision": ratio(true_mules, len(chosen)),
    }


def pattern_recall(rows: pl.DataFrame, membership: pl.DataFrame) -> dict:
    """Recall at the threshold for each pattern type, and for laundering in no pattern.

    ``rows`` holds ``tx_index``, ``label`` and ``flagged``; ``membership`` holds
    ``tx_index`` and ``pattern_type``. A transaction in several types counts in each.
    """
    laundering = rows.filter(pl.col("label") == 1).select("tx_index", "flagged")
    pairs = membership.select("tx_index", "pattern_type").unique()
    joined = laundering.join(pairs, on="tx_index", how="inner")

    def score(part: pl.DataFrame) -> dict:
        flagged = int(part["flagged"].sum())
        return {
            "transactions": part.height,
            "flagged": flagged,
            "recall": ratio(flagged, part.height),
        }

    result = {name: score(joined.filter(pl.col("pattern_type") == name)) for name in PATTERN_TYPES}
    result["no pattern"] = score(laundering.join(pairs, on="tx_index", how="anti"))
    return {
        "by_pattern": result,
        "in_more_than_one_pattern": joined.group_by("tx_index")
        .len()
        .filter(pl.col("len") > 1)
        .height,
    }


def time_to_detection(
    pattern: pl.DataFrame,
    matches: pl.DataFrame,
    flagged: pl.DataFrame,
    start: datetime,
    end: datetime | None,
) -> dict:
    """Never-flagged rate and median minutes to detection, with and without crossing.

    ``pattern`` is the parsed pattern rows, ``matches`` the exact ``(row_id, tx_index)``
    pairs and ``flagged`` the ``tx_index`` of the evaluated rows at or above the threshold.
    """
    inside = pl.col("timestamp") >= start
    if end is not None:
        inside &= pl.col("timestamp") < end
    detected = pl.col("tx_index").is_in(flagged["tx_index"].implode()).fill_null(False)
    matched = pl.col("tx_index").is_not_null()
    attempts = (
        pattern.join(matches.select("row_id", "tx_index"), on="row_id", how="left")
        .group_by("attempt_id")
        .agg(
            # The clock starts at the earliest matched transaction, not the file's first line.
            pl.col("timestamp").filter(matched).min().alias("first"),
            inside.any().alias("has_rows"),
            (inside & matched).any().alias("evaluated"),
            ((~inside & matched).any() | pl.col("attempt_cut_off").any()).alias("crossing"),
            pl.col("timestamp").filter(inside & detected).min().alias("detected"),
        )
        .filter(pl.col("has_rows"))
    )
    # Unmatched pattern rows are not membership, so an attempt with a pattern row in the
    # period but no matched transaction in it is left out of every rate.
    unmatched = int((~attempts["evaluated"]).sum())
    attempts = attempts.filter(pl.col("evaluated"))

    def summarise(part: pl.DataFrame) -> dict:
        hits = part.filter(pl.col("detected").is_not_null())
        minutes = [
            (found - first).total_seconds() / 60
            for first, found in zip(hits["first"], hits["detected"], strict=True)
        ]
        return {
            "attempts": part.height,
            "never_flagged": part.height - hits.height,
            "never_flagged_rate": ratio(part.height - hits.height, part.height),
            "median_minutes": median(minutes) if minutes else "none",
        }

    return {
        "attempts_without_matched_transaction": unmatched,
        "crossing_attempts": int(attempts["crossing"].sum()),
        "with_crossing": summarise(attempts),
        "without_crossing": summarise(attempts.filter(~pl.col("crossing"))),
    }


def seed_spread(values: list[float]) -> dict:
    """Mean and sample standard deviation."""
    return {
        "values": values,
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)),
    }
