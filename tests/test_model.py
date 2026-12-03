"""Tests of the model harness on small made-up tables. No real data is read."""

import json
from datetime import datetime

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest

from mulenet import model
from mulenet.features import FEATURE_COLUMNS
from mulenet.guards import TestSplitLockedError

LABEL = model.LABEL_COLUMN
SENDER = model.SENDER_COLUMN


def synthetic(count: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    senders = rng.integers(0, 40, count)
    # Each sender has its own level, so the per-sender peaks differ.
    fan_out = rng.integers(0, 5, count) + 3 * senders
    laundering = rng.random(count) < 0.02 + 0.3 * (fan_out > 100)
    minutes = [None if i % 5 == 0 else float(v) for i, v in enumerate(rng.random(count) * 100)]
    return pl.DataFrame(
        {
            "tx_index": np.arange(count),
            SENDER: [f"B:{k}" for k in senders],
            LABEL: laundering.astype(int),
            "fan_in_1d": rng.integers(0, 5, count),
            "fan_in_7d": rng.integers(0, 9, count),
            "fan_out_1d": rng.integers(0, 5, count),
            "fan_out_7d": fan_out,
            "minutes_since_last_in": pl.Series(minutes, dtype=pl.Float64),
            "inflow_share_left_24h": rng.random(count),
            "is_round_100": (rng.random(count) < 0.01).astype(int),
            "is_round_1000": np.zeros(count, dtype=int),  # constant on purpose
            "is_self_transfer": (rng.random(count) < 0.1).astype(int),
        }
    )


@pytest.fixture(scope="module")
def tables():
    return synthetic(4000, seed=1), synthetic(2000, seed=2)


@pytest.fixture(scope="module")
def report(tables):
    return model.run_ablations(*tables, resamples=30)


def test_f1_is_zero_when_empty_and_matches_the_formula():
    assert float(model.f1_from_counts(0, 0, 0)) == 0.0
    assert float(model.f1_from_counts(3, 5, 6)) == pytest.approx(2 * 3 / (2 * 3 + 2 + 3))


def test_metrics_counts_and_included_rows():
    labels = np.array([1, 1, 0, 0, 1])
    flagged = np.array([True, False, True, False, True])
    result = model.metrics(labels, flagged)
    assert (result["tp"], result["fp"], result["fn"]) == (2, 1, 1)
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["f1"] == pytest.approx(2 * 2 / (2 * 2 + 1 + 1))
    only_first_two = np.array([True, True, False, False, False])
    assert model.metrics(labels, flagged, only_first_two)["rows"] == 2


def test_best_threshold_known_case_and_flags_at_or_above():
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    labels = np.array([1, 1, 0, 1])
    assert model.best_threshold(scores, labels) == 0.6


def test_best_threshold_matches_a_slow_search_with_ties_taking_the_highest():
    rng = np.random.default_rng(0)
    for _ in range(20):
        scores = np.round(rng.random(60), 1)
        labels = (rng.random(60) < 0.3).astype(int)
        if not labels.any():
            continue
        best = max((model.metrics(labels, scores >= t)["f1"], t) for t in np.unique(scores))
        assert model.best_threshold(scores, labels) == best[1]


def test_best_threshold_refuses_no_positives():
    with pytest.raises(ValueError):
        model.best_threshold(np.array([0.1, 0.2]), np.array([0, 0]))


def test_bootstrap_first_draw_comes_from_seed_zero():
    labels = (np.arange(50) % 3 == 0).astype(int)
    flagged = np.arange(50) % 2 == 0
    everyone = np.ones(50, dtype=bool)
    draws = model.bootstrap_f1(labels, {"a": (flagged, everyone)}, resamples=1)
    rows = np.random.default_rng(0).integers(0, 50, size=50)
    expected = model.metrics(labels[rows], flagged[rows])["f1"]
    assert draws["a"][0] == pytest.approx(expected)


def test_bootstrap_is_reproducible_shared_across_runs_and_depends_on_the_seed():
    rng = np.random.default_rng(3)
    labels = (rng.random(300) < 0.2).astype(int)
    flagged = rng.random(300) < 0.3
    everyone = np.ones(300, dtype=bool)
    runs = {"a": (flagged, everyone), "b": (flagged, everyone)}
    first = model.bootstrap_f1(labels, runs, resamples=25)
    again = model.bootstrap_f1(labels, runs, resamples=25)
    assert np.array_equal(first["a"], again["a"])
    # Identical predictions on identical draws give identical F1 on every resample.
    assert np.array_equal(first["a"], first["b"])
    other = model.bootstrap_f1(labels, runs, resamples=25, seed=1)
    assert not np.array_equal(first["a"], other["a"])


def test_bootstrap_ignores_draws_on_rows_that_are_not_included():
    # Every row is positive. Only the first 20 are flagged, and only the last 20 are included.
    labels = np.ones(40, dtype=int)
    flagged = np.arange(40) < 20
    last_half = np.arange(40) >= 20
    draws = model.bootstrap_f1(labels, {"a": (flagged, last_half)}, resamples=5)
    assert np.array_equal(draws["a"], np.zeros(5))
    everyone = np.ones(40, dtype=bool)
    assert np.all(model.bootstrap_f1(labels, {"a": (flagged, everyone)}, 5)["a"] > 0)


def test_keep_rule():
    assert model.keep_group(0.02, 0.001)
    assert not model.keep_group(0.02, 0.0)
    assert not model.keep_group(0.02, -0.01)
    assert not model.keep_group(-0.02, 0.5)
    assert not model.keep_group(0.0, 0.0)


def test_busy_senders_use_each_senders_peak_at_the_99th_percentile():
    rows = [{SENDER: f"B:{i}", "fan_out_7d": i} for i in range(100)]
    rows += [{SENDER: "B:0", "fan_out_7d": 0}]
    busy, cutoff = model.busy_senders(pl.DataFrame(rows))
    assert cutoff == pytest.approx(98.01)
    # 98 is below 98.01, so only the sender with the largest peak is busy.
    assert busy.to_list() == ["B:99"]


def test_features_matrix_has_nan_for_missing_and_refuses_ids():
    table = synthetic(20, seed=0)
    matrix = model.features_matrix(table, ["minutes_since_last_in", "fan_in_1d"])
    assert np.isnan(matrix[0, 0]) and not np.isnan(matrix[1, 0])
    for bad in (SENDER, "tx_index", LABEL):
        with pytest.raises(ValueError):
            model.features_matrix(table, [bad])


def write_split_files(tmp_path, split_rows):
    """Ten made-up train rows: a parquet file, a feature file and a split file."""
    table = synthetic(10, seed=0)
    transactions = table.select("tx_index", SENDER, LABEL).with_columns(
        pl.lit(datetime(2022, 9, 1)).alias("timestamp")
    )
    parquet = tmp_path / "hi_small.parquet"
    transactions.write_parquet(parquet)
    features_dir = tmp_path / "features"
    features_dir.mkdir()
    table.drop(SENDER, LABEL).write_parquet(features_dir / "train.parquet")
    split = {
        "t1": "2022-09-03T00:00:00",
        "t2": "2022-09-04T00:00:00",
        "splits": {"train": {"rows": split_rows}},
    }
    split_path = tmp_path / "split.json"
    split_path.write_text(json.dumps(split), encoding="utf-8")
    return parquet, split_path, features_dir


def test_load_table_joins_features_and_labels(tmp_path):
    parquet, split_path, features_dir = write_split_files(tmp_path, split_rows=10)
    table = model.load_table("train", features_dir, parquet, split_path)
    assert table.height == 10
    assert {SENDER, LABEL, *FEATURE_COLUMNS} <= set(table.columns)


def test_load_table_raises_when_rows_do_not_match_the_split_file(tmp_path):
    parquet, split_path, features_dir = write_split_files(tmp_path, split_rows=11)
    with pytest.raises(ValueError, match="do not match"):
        model.load_table("train", features_dir, parquet, split_path)


def test_test_split_is_refused(monkeypatch):
    monkeypatch.delenv("MULENET_OPEN_TEST", raising=False)
    with pytest.raises(TestSplitLockedError):
        model.load_table("test")


def test_fixed_rounds_and_settings_are_passed_to_lightgbm(tables, monkeypatch):
    seen = {}
    real_train = lgb.train

    def spy(params, dataset, num_boost_round):
        seen.update(params=params, rounds=num_boost_round)
        return real_train(params, dataset, num_boost_round=num_boost_round)

    monkeypatch.setattr(model.lgb, "train", spy)
    model.run_model(*tables, FEATURE_COLUMNS)
    assert seen["rounds"] == 300
    assert seen["params"]["learning_rate"] == 0.05
    assert seen["params"]["num_leaves"] == 63
    assert seen["params"]["min_data_in_leaf"] == 100
    assert seen["params"]["seed"] == 0
    assert not {"scale_pos_weight", "is_unbalance", "early_stopping_round"} & set(seen["params"])


def test_validation_labels_do_not_affect_fitting_or_the_threshold(tables):
    train, validation = tables
    flipped = validation.with_columns((1 - pl.col(LABEL)).alias(LABEL))
    first = model.run_model(train, validation, FEATURE_COLUMNS)
    second = model.run_model(train, flipped, FEATURE_COLUMNS)
    assert first["threshold"] == second["threshold"]
    assert first["train"] == second["train"]
    assert np.array_equal(first["validation_flagged"], second["validation_flagged"])


def test_runs_are_repeatable(tables):
    first = model.run_model(*tables, FEATURE_COLUMNS)
    second = model.run_model(*tables, FEATURE_COLUMNS)
    assert first["threshold"] == second["threshold"]
    assert np.array_equal(first["validation_flagged"], second["validation_flagged"])


def test_every_run_uses_the_same_rows(report, tables):
    train, validation = tables
    assert report["rows"] == {
        "train": {"rows": 4000, "laundering": int(train[LABEL].sum())},
        "validation": {"rows": 2000, "laundering": int(validation[LABEL].sum())},
    }
    for name in ("baseline", "without_7day", "without_round"):
        assert report["runs"][name]["train"]["rows"] == 4000
        assert report["runs"][name]["validation"]["rows"] == 2000


def test_constant_feature_is_dropped_regardless(report):
    assert report["constant_on_train"] == ["is_round_1000"]
    assert "is_round_1000" in report["dropped_features"]
    assert set(report["kept_features"]) | set(report["dropped_features"]) == set(FEATURE_COLUMNS)
    assert not set(report["kept_features"]) & set(report["dropped_features"])


def test_report_says_the_keep_decision_used_validation_labels(report):
    assert report["keep_decision_used_validation_labels"] is True


def test_group_decisions_follow_the_keep_rule(report):
    for group, entry in report["groups"].items():
        assert entry["kept"] == model.keep_group(entry["gain"], entry["ci95"][0])
        in_dropped = set(entry["features"]) <= set(report["dropped_features"])
        assert in_dropped == (not entry["kept"]), group


def test_busy_check_counts_removed_rows(report, tables):
    train, validation = tables
    busy, _ = model.busy_senders(train)
    expected_train = int(train[SENDER].is_in(busy.implode()).sum())
    expected_validation = int(validation[SENDER].is_in(busy.implode()).sum())
    info = report["busy_accounts"]
    assert info["train"]["rows_removed"] == expected_train
    assert info["validation"]["rows_removed"] == expected_validation
    removed_run = report["runs"]["busy_removed"]
    assert removed_run["train"]["rows"] == 4000 - expected_train
    assert removed_run["validation"]["rows"] == 2000 - expected_validation
    assert "busy_removed" in report["comparisons"]
    assert "kept" not in report["comparisons"]["busy_removed"]
