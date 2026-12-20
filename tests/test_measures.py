"""Every pre-registered measure on hand-built rows."""

from datetime import datetime, timedelta

import polars as pl
import pytest

from mulenet import measures

START = datetime(2022, 9, 9)


def at(day: int, minute: int = 0) -> datetime:
    return START + timedelta(days=day, minutes=minute)


def test_alert_ties_are_ordered_by_tx_index():
    rows = pl.DataFrame(
        {
            "tx_index": [3, 1, 2],
            "timestamp": [at(0)] * 3,
            "score": [0.5, 0.5, 0.9],
            "label": [1, 0, 0],
        }
    )
    result = measures.alert_budget(rows, {"day": (at(0), at(1))}, budget=2)["day"]
    # The alerts are rows 2 and 1; row 3 ties with row 1 and loses.
    assert (result["alerts"], result["caught"], result["recall"]) == (2, 0, 0.0)


def test_small_and_empty_periods():
    rows = pl.DataFrame(
        {"tx_index": [0, 1], "timestamp": [at(2), at(5)], "score": [0.1, 0.2], "label": [1, 0]}
    )
    result = measures.alert_budget(rows, measures.alert_periods(at(0), None))
    assert list(result) == ["2022-09-09", "2022-09-10", "later dates"]
    pooled = result["later dates"]
    assert (pooled["alerts"], pooled["caught"], pooled["precision"]) == (2, 1, 0.5)
    assert result["2022-09-09"]["alerts"] == 0
    assert result["2022-09-09"]["precision"] == 0.0


def test_two_day_period_has_no_pool():
    assert list(measures.alert_periods(at(0), at(2))) == ["2022-09-09", "2022-09-10"]


def test_mule_ranking_ties_receivers_and_few_accounts():
    rows = pl.DataFrame(
        {
            "from_account_key": ["b", "a", "c", "a"],
            "to_account_key": ["x", "y", "b", "y"],
            "score": [0.9, 0.9, 0.1, 0.2],
            "label": [0, 0, 1, 0],
        }
    )
    # a and b tie; a comes first and is not a mule.
    assert measures.mule_ranking(rows, top=1)["true_mules"] == 0
    result = measures.mule_ranking(rows)
    # b received laundering and c sent it. All three senders are ranked.
    assert (result["sender_accounts"], result["ranked"], result["true_mules"]) == (3, 3, 2)


def test_pattern_recall_with_overlap_and_no_pattern():
    rows = pl.DataFrame(
        {"tx_index": [0, 1, 2, 3], "label": [1, 1, 1, 0], "flagged": [True, False, True, True]}
    )
    membership = pl.DataFrame(
        {"tx_index": [0, 0, 1, 3], "pattern_type": ["CYCLE", "STACK", "CYCLE", "CYCLE"]}
    )
    result = measures.pattern_recall(rows, membership)
    by_pattern = result["by_pattern"]
    assert (by_pattern["CYCLE"]["transactions"], by_pattern["CYCLE"]["recall"]) == (2, 0.5)
    assert by_pattern["STACK"]["recall"] == 1.0
    assert by_pattern["no pattern"] == {"transactions": 1, "flagged": 1, "recall": 1.0}
    assert by_pattern["RANDOM"]["transactions"] == 0
    assert result["in_more_than_one_pattern"] == 1


def pattern_frame(rows):
    """Rows of (row_id, attempt_id, timestamp, cut_off)."""
    return pl.DataFrame(
        rows, schema=["row_id", "attempt_id", "timestamp", "attempt_cut_off"], orient="row"
    )


def test_time_to_detection_with_crossing_and_never_flagged_attempts():
    pattern = pattern_frame(
        [
            (0, 0, at(0, 0), False),  # inside, detected after 5 minutes
            (1, 0, at(0, 5), False),
            (2, 1, at(-1), False),  # crosses the start, detected a day and 2 minutes later
            (3, 1, at(0, 2), False),
            (4, 2, at(0, 3), False),  # never flagged
            (5, 3, at(-1), False),  # wholly before the period: not counted
        ]
    )
    matches = pl.DataFrame({"row_id": range(6), "tx_index": range(10, 16)})
    flagged = pl.DataFrame({"tx_index": [11, 12, 13]})
    result = measures.time_to_detection(pattern, matches, flagged, at(0), None)
    assert result["crossing_attempts"] == 1
    assert result["with_crossing"]["attempts"] == 3
    assert result["with_crossing"]["never_flagged"] == 1
    assert result["with_crossing"]["median_minutes"] == pytest.approx((5 + 1442) / 2)
    assert result["without_crossing"]["median_minutes"] == 5


def test_median_is_none_when_nothing_is_flagged():
    pattern = pattern_frame([(0, 0, at(0), True)])
    matches = pl.DataFrame({"row_id": [0], "tx_index": [1]})
    flagged = pl.DataFrame({"tx_index": []}, schema={"tx_index": pl.Int64})
    result = measures.time_to_detection(pattern, matches, flagged, at(0), None)
    assert result["with_crossing"]["median_minutes"] == "none"
    assert result["with_crossing"]["never_flagged_rate"] == 1.0
    assert result["without_crossing"]["attempts"] == 0


def test_seed_spread_uses_the_sample_standard_deviation():
    result = measures.seed_spread([1.0, 2.0, 3.0])
    assert (result["mean"], result["sd"]) == (2.0, 1.0)


def test_clock_starts_at_the_earliest_matched_transaction():
    pattern = pattern_frame(
        [
            (0, 0, at(0, 0), False),  # unmatched: cannot start the clock
            (1, 0, at(0, 10), False),
            (2, 0, at(0, 14), False),
        ]
    )
    matches = pl.DataFrame({"row_id": [1, 2], "tx_index": [21, 22]})
    flagged = pl.DataFrame({"tx_index": [22]})
    result = measures.time_to_detection(pattern, matches, flagged, at(0), None)
    assert result["with_crossing"]["median_minutes"] == 4


def test_attempts_without_a_matched_transaction_are_left_out_and_counted():
    pattern = pattern_frame(
        [
            (0, 0, at(0, 0), False),  # no row of this attempt matches
            (1, 1, at(0, 1), False),
            (2, 2, at(-1), False),  # wholly before the period: not an exclusion
        ]
    )
    matches = pl.DataFrame({"row_id": [1, 2], "tx_index": [31, 32]})
    flagged = pl.DataFrame({"tx_index": [], "x": []}, schema={"tx_index": pl.Int64, "x": pl.Int64})
    result = measures.time_to_detection(pattern, matches, flagged, at(0), None)
    assert result["attempts_without_matched_transaction"] == 1
    assert result["with_crossing"]["attempts"] == 1
    assert result["with_crossing"]["never_flagged"] == 1


def test_an_unmatched_row_outside_the_period_does_not_make_an_attempt_cross():
    pattern = pattern_frame(
        [
            (0, 0, at(-1), False),  # unmatched, before the period
            (1, 0, at(0, 1), False),
            (2, 1, at(-1), False),  # matched, before the period
            (3, 1, at(0, 2), False),
        ]
    )
    matches = pl.DataFrame({"row_id": [1, 2, 3], "tx_index": [41, 42, 43]})
    flagged = pl.DataFrame({"tx_index": [41, 43]})
    result = measures.time_to_detection(pattern, matches, flagged, at(0), None)
    assert result["crossing_attempts"] == 1
    assert result["without_crossing"]["attempts"] == 1


def test_a_cut_off_attempt_crosses_even_with_every_matched_row_inside():
    pattern = pattern_frame([(0, 0, at(0, 1), True), (1, 0, at(0, 2), True)])
    matches = pl.DataFrame({"row_id": [0, 1], "tx_index": [51, 52]})
    flagged = pl.DataFrame({"tx_index": [52]})
    result = measures.time_to_detection(pattern, matches, flagged, at(0), at(1))
    assert result["crossing_attempts"] == 1
    assert result["without_crossing"]["attempts"] == 0
