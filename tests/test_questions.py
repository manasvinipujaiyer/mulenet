"""Tests of the Week 12 questions and candidate on small made-up data."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
from test_diagnostics import make_data
from test_model import synthetic

from mulenet import candidates, questions
from mulenet.features import INPUT_COLUMNS, compute_features
from mulenet.model import KEPT_FEATURES, SENDER_COLUMN, run_model

START = datetime(2022, 9, 1)


def transactions(rows) -> pl.DataFrame:
    """Rows of (hours, sender, receiver, amount, paid currency, received currency)."""
    return pl.DataFrame(
        [
            {
                "tx_index": i,
                "timestamp": START + timedelta(hours=hours),
                "from_account_key": sender,
                "to_account_key": receiver,
                "amount_received": float(amount),
                "receiving_currency": received,
                "amount_paid": float(amount),
                "payment_currency": paid,
            }
            for i, (hours, sender, receiver, amount, paid, received) in enumerate(rows)
        ]
    ).select(INPUT_COLUMNS)


def gap_history() -> pl.DataFrame:
    # A pays five times so that its later rows fall in the 5-19 bucket.
    rows = [(0, "A", f"X{k}", 1, "USD", "USD") for k in range(6)]
    rows += [
        (30, "B", "A", 10, "EUR", "EUR"),
        (31, "A", "C", 1, "USD", "USD"),  # inflow, but only in another currency
        (31, "A", "C", 1, "EUR", "EUR"),  # present
        (54, "A", "C", 1, "EUR", "EUR"),  # exactly 24 h later: still in the window
        (55, "A", "C", 1, "EUR", "EUR"),  # no inflow in the window
    ]
    return transactions(rows)


def test_inflow_gap_reasons_split_the_missing_values():
    history = gap_history()
    result = questions.inflow_gap_reasons(history, {"train": compute_features(history)})["train"]
    assert result["inflow_but_none_in_payment_currency"] == 1
    assert result["missing"] == (
        result["no_inflow_any_currency"] + result["inflow_but_none_in_payment_currency"]
    )
    # The row at hour 0 with five same-time rows before it, and the row at hour 55.
    assert result["no_inflow_any_currency"] == result["missing"] - 1 > 0


def test_inflow_gap_reasons_fail_if_the_counts_do_not_sum():
    history = gap_history()
    features = compute_features(history).with_columns(
        inflow_share_left_24h=pl.lit(None, dtype=pl.Float64)
    )
    with pytest.raises(ValueError, match="do not sum"):
        questions.inflow_gap_reasons(history, {"train": features})


def test_inflow_gap_reasons_sum_on_random_data(tmp_path):
    parquet, _, _, _ = make_data(tmp_path, daily=(400, 400, 400, 5))
    history = pl.read_parquet(parquet).select(INPUT_COLUMNS)
    result = questions.inflow_gap_reasons(history, {"train": compute_features(history)})
    assert result["train"]["bucket_rows"] > 0


def test_top_senders_break_ties_by_key_ascending():
    train = pl.DataFrame({SENDER_COLUMN: ["c", "b", "a", "d"], "fan_out_7d": [5, 5, 1, 9]})
    assert questions.top_senders(train, 2)[SENDER_COLUMN].to_list() == ["d", "b"]


def test_extreme_senders_and_seven_day_by_day():
    train, validation = synthetic(4000, seed=1), synthetic(2000, seed=2)
    baseline = run_model(train, validation, KEPT_FEATURES)
    extreme = questions.extreme_senders(train, validation, baseline, resamples=20, count=3)
    assert extreme["senders"] == 3
    assert extreme["run_removed"]["validation"]["rows"] == (
        validation.height - extreme["validation"]["rows_removed"]
    )
    days = np.array(["d1"] * 1200 + ["d2"] * 800)
    result = questions.seven_day_by_day(train, validation, days, baseline, resamples=20)
    assert [result["days"][d]["with_7day"]["rows"] for d in ("d1", "d2")] == [1200, 800]
    low, high = result["days"]["d1"]["comparison"]["ci95"]
    assert low <= high


def test_reports_run_end_to_end(tmp_path):
    parquet, split_path, features_dir, table = make_data(tmp_path)
    report = questions.build_report(features_dir, parquet, split_path, resamples=10, count=2)
    assert [day["rows"] for day in report["train_days"]] == [150, 150]
    assert list(report["seven_day_by_day"]["days"]) == ["2022-09-03"]

    report = candidates.build_report(features_dir, parquet, split_path, resamples=10)
    result = report["day_zero"]
    assert result["day0_train_rows"] == 150
    assert result["runs"]["without_day0"]["train"]["rows"] == 150
    assert result["runs"]["with_day0"]["train"]["rows"] == 300
    assert result["comparison"]["first"] == "without_day0"
