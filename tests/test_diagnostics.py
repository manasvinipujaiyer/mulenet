"""Tests of the train-versus-validation diagnostics on small made-up data."""

import json
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from mulenet import diagnostics
from mulenet.features import compute_features

START = datetime(2022, 9, 1)
T1 = START + timedelta(days=2)
T2 = START + timedelta(days=3)
DAILY = (150, 150, 150, 20)


def make_data(tmp_path, daily=DAILY):
    """A parquet file, feature files and a split file for four made-up days."""
    rng = np.random.default_rng(0)
    rows = []
    for day, count in enumerate(daily):
        for _ in range(count):
            sender = int(rng.integers(0, 12))
            receiver = sender if rng.random() < 0.1 else int(rng.integers(0, 12))
            rows.append(
                {
                    "timestamp": START + timedelta(days=day, minutes=int(rng.integers(0, 1440))),
                    "from_account_key": f"B:{sender}",
                    "to_account_key": f"B:{receiver}",
                    "amount_received": float(rng.integers(1, 500)),
                    "receiving_currency": "USD",
                    "amount_paid": float(rng.integers(1, 500)),
                    "payment_currency": "USD",
                    "is_laundering": bool(rng.random() < 0.05),
                }
            )
    rows.sort(key=lambda row: row["timestamp"])
    table = pl.DataFrame([{"tx_index": i, **row} for i, row in enumerate(rows)])
    parquet = tmp_path / "hi_small.parquet"
    table.write_parquet(parquet)

    before = table.filter(pl.col("timestamp") < T2)
    features = compute_features(before)
    features_dir = tmp_path / "features"
    features_dir.mkdir()
    keys = {
        "train": before.filter(pl.col("timestamp") < T1),
        "validation": before.filter(pl.col("timestamp") >= T1),
    }
    for name, frame in keys.items():
        features.join(frame.select("tx_index"), on="tx_index", how="semi").write_parquet(
            features_dir / f"{name}.parquet"
        )
    split = {
        "anchor": START.isoformat(),
        "t1": T1.isoformat(),
        "t2": T2.isoformat(),
        "t1_day": 2,
        "t2_day": 3,
        "daily_transactions": list(daily),
        "splits": {
            "train": {"rows": keys["train"].height},
            "validation": {"rows": keys["validation"].height},
            "test": {"rows": daily[3]},
        },
    }
    split_path = tmp_path / "split.json"
    split_path.write_text(json.dumps(split), encoding="utf-8")
    return parquet, split_path, features_dir, table


def quantity(raw_gap, reweighted_gap):
    return {"raw_gap": raw_gap, "reweighted_gap": reweighted_gap}


def test_prior_counts_on_a_hand_built_graph():
    # A->B at 0, B->A at 1, A->C at 1, A->A at 2 (a self-transfer, never history).
    sender = np.array([0, 1, 0, 0])
    receiver = np.array([1, 0, 2, 0])
    times = np.array([0, 1, 1, 2])
    # Row 2 sees row 1 (same time) and row 0. Row 3 sees all three, not itself.
    assert diagnostics.prior_counts(sender, receiver, times).tolist() == [0, 1, 2, 3]


def test_buckets_follow_the_stated_edges():
    counts = np.array([0, 1, 2, 4, 5, 19, 20, 100])
    assert diagnostics.bucket_of(counts).tolist() == [0, 1, 2, 2, 3, 3, 4, 4]


def test_merge_small_bucket_into_the_neighbour_with_fewer_validation_rows():
    groups, merges = diagnostics.merge_buckets(
        [10, 10, 10, 10, 10], [600, 100, 700, 800, 900], minimum=500
    )
    assert groups == [[0, 1], [2], [3], [4]]
    assert merges[0]["merged"] == ["0", "1"]


def test_merge_does_nothing_when_every_bucket_is_large_enough():
    groups, merges = diagnostics.merge_buckets([5] * 5, [500] * 5, minimum=500)
    assert groups == [[0], [1], [2], [3], [4]] and merges == []


def test_merge_bucket_with_no_train_rows():
    groups, merges = diagnostics.merge_buckets([10, 0, 10, 10, 10], [900] * 5, minimum=500)
    assert groups == [[0, 1], [2], [3], [4]]
    assert "train rows 0" in merges[0]["reason"]


def test_reweighting_removes_a_gap_that_is_only_a_difference_in_mix():
    train_flag = np.array([True] * 50 + [False] * 150)
    train_group = np.array([0] * 100 + [1] * 100)
    validation_flag = np.zeros(80, dtype=bool)
    validation_group = np.ones(80, dtype=int)
    result = diagnostics.reweigh(train_flag, train_group, validation_flag, validation_group, 2)
    assert result["raw_gap"] == pytest.approx(0 - 0.25)
    assert result["reweighted_train_rate"] == 0.0
    assert result["reweighted_gap"] == 0.0
    # Group 0 has no validation rows: reported as missing, not as a warning or a NaN.
    assert result["by_group"][0]["validation_rate"] is None


def test_verdict_a_when_every_non_negligible_gap_shrinks_to_a_quarter():
    result = diagnostics.classify({"x": quantity(-0.20, -0.04), "y": quantity(0.10, 0.02)}, True)
    assert result["verdict"].startswith("(a)")


def test_verdict_b_when_any_non_negligible_gap_stays_large():
    result = diagnostics.classify({"x": quantity(-0.20, -0.04), "y": quantity(0.10, 0.08)}, True)
    assert result["verdict"].startswith("(b)")
    assert result["explained"] == {"x": True, "y": False}


def test_verdict_ignores_a_negligible_quantity():
    result = diagnostics.classify({"x": quantity(0.005, 0.005), "y": quantity(0.10, 0.01)}, True)
    assert result["verdict"].startswith("(a)")
    assert result["negligible"] == ["x"]


def test_verdict_edge_cases():
    exactly_a_quarter = diagnostics.classify({"x": quantity(0.20, 0.05)}, True)
    assert exactly_a_quarter["verdict"].startswith("(a)")
    assert diagnostics.classify({"x": quantity(0.20, -0.05)}, True)["verdict"].startswith("(a)")
    assert diagnostics.classify({"x": quantity(0.20, 0.0501)}, True)["verdict"].startswith("(b)")


def test_verdict_c_whenever_a_mechanical_check_fails():
    result = diagnostics.classify({"x": quantity(-0.20, 0.0)}, False)
    assert result["verdict"].startswith("(c)")


def test_report_on_made_up_data(tmp_path):
    parquet, split_path, features_dir, table = make_data(tmp_path)
    report = diagnostics.build_report(parquet, split_path, features_dir, minimum=5)
    assert report["mechanical_ok"] is True
    assert all(check["ok"] for check in report["mechanical_checks"])
    # Test-period rows (day 3) are never used.
    assert [row["rows"] for row in report["by_day"]["train"]] == [150, 150]
    assert [row["rows"] for row in report["by_day"]["validation"]] == [150]
    day_zero = table.filter(pl.col("timestamp") < START + timedelta(days=1))
    expected = (day_zero["from_account_key"] == day_zero["to_account_key"]).mean()
    assert report["by_day"]["train"][0]["self_transfer_share"] == pytest.approx(expected)
    assert report["conclusion"]["verdict"] in diagnostics.VERDICTS.values()
    names = set(report["matched_history"]["quantities"])
    assert names == {
        "minutes_since_last_in_missing",
        "inflow_share_left_24h_missing",
        "self_transfer",
    }


LABEL_WORDS = ("laundering", "label")


def label_leaks(frames: dict[str, pl.DataFrame], report: dict) -> list[str]:
    """Label columns in the loaded tables, and label-derived keys anywhere in the report."""

    def keys(value):
        if isinstance(value, dict):
            for key, inner in value.items():
                yield str(key)
                yield from keys(inner)
        elif isinstance(value, list):
            for inner in value:
                yield from keys(inner)

    columns = [c for frame in frames.values() for c in frame.columns]
    names = [*columns, *keys(report)]
    return [name for name in names if any(word in name.lower() for word in LABEL_WORDS)]


def test_no_labels_are_loaded_or_reported(tmp_path):
    parquet, split_path, features_dir, _ = make_data(tmp_path)
    # The made-up file does hold a label column, so the loader has something to drop.
    assert "is_laundering" in pl.read_parquet(parquet).columns
    _, _, history, frames = diagnostics.load_frames(parquet, split_path, features_dir)
    report = diagnostics.build_report(parquet, split_path, features_dir, minimum=5)
    assert label_leaks({"history": history, **frames}, report) == []


def test_the_label_check_fails_if_a_label_column_or_key_appears(tmp_path):
    parquet, split_path, features_dir, table = make_data(tmp_path)
    _, _, history, frames = diagnostics.load_frames(parquet, split_path, features_dir)
    leaky_frames = {"history": history.with_columns(table["is_laundering"].head(history.height))}
    assert label_leaks(leaky_frames, {}) == ["is_laundering"]
    assert label_leaks({}, {"by_day": [{"laundering_rate": 0.1}]}) == ["laundering_rate"]


def test_wrong_daily_counts_give_verdict_c(tmp_path):
    parquet, split_path, features_dir, _ = make_data(tmp_path)
    split = json.loads(split_path.read_text(encoding="utf-8"))
    split["daily_transactions"][1] += 1
    split_path.write_text(json.dumps(split), encoding="utf-8")
    report = diagnostics.build_report(parquet, split_path, features_dir, minimum=5)
    assert report["mechanical_ok"] is False
    assert report["conclusion"]["verdict"].startswith("(c)")


def test_wrong_split_row_count_gives_verdict_c(tmp_path):
    parquet, split_path, features_dir, _ = make_data(tmp_path)
    split = json.loads(split_path.read_text(encoding="utf-8"))
    split["splits"]["validation"]["rows"] += 1
    split_path.write_text(json.dumps(split), encoding="utf-8")
    report = diagnostics.build_report(parquet, split_path, features_dir, minimum=5)
    assert report["conclusion"]["verdict"].startswith("(c)")
