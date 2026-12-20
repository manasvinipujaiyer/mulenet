"""Tests of the Week 12 modules on small made-up tables. No real data is read."""

import json

import numpy as np
import polars as pl
import pytest
from test_diagnostics import make_data
from test_model import synthetic

from mulenet import strict_minute
from mulenet.features import FEATURE_COLUMNS
from mulenet.model import KEPT_FEATURES, LABEL_COLUMN, SENDER_COLUMN


def feature_frame(table: pl.DataFrame) -> pl.DataFrame:
    return table.select("tx_index", *FEATURE_COLUMNS)


@pytest.fixture(scope="module")
def tables():
    return synthetic(4000, seed=1), synthetic(2000, seed=2)


def test_kept_features_are_the_seven_from_week_11():
    assert KEPT_FEATURES == [
        "fan_in_1d",
        "fan_in_7d",
        "fan_out_1d",
        "fan_out_7d",
        "minutes_since_last_in",
        "inflow_share_left_24h",
        "is_self_transfer",
    ]


# Part A: strict-minute


def test_with_features_replaces_the_features_and_keeps_rows_label_and_sender(tables):
    train, _ = tables
    other = feature_frame(train).with_columns(fan_in_1d=pl.lit(99))
    result = strict_minute.with_features(train, other)
    assert result["fan_in_1d"].to_list() == [99] * train.height
    assert result["tx_index"].to_list() == train["tx_index"].to_list()
    assert result[LABEL_COLUMN].to_list() == train[LABEL_COLUMN].to_list()
    assert result[SENDER_COLUMN].to_list() == train[SENDER_COLUMN].to_list()
    assert result.columns == ["tx_index", SENDER_COLUMN, LABEL_COLUMN, *FEATURE_COLUMNS]


def test_with_features_refuses_different_rows(tables):
    train, _ = tables
    shifted = feature_frame(train).with_columns(tx_index=pl.col("tx_index") + 1)
    with pytest.raises(ValueError):
        strict_minute.with_features(train, shifted)
    with pytest.raises(ValueError):
        strict_minute.with_features(train, feature_frame(train).head(10))


def test_changed_rows_counts_differences_and_treats_two_missing_values_as_equal(tables):
    train, _ = tables
    unchanged = strict_minute.changed_rows(train, train)
    assert unchanged["any_kept_feature"] == 0 and unchanged["share"] == 0.0
    edited = train.with_columns(
        pl.when(pl.col("tx_index") < 10)
        .then(pl.lit(1000))
        .otherwise(pl.col("fan_in_1d"))
        .alias("fan_in_1d")
    )
    changed = strict_minute.changed_rows(train, edited)
    assert changed["by_feature"]["fan_in_1d"] > 0
    assert changed["any_kept_feature"] == changed["by_feature"]["fan_in_1d"]
    assert changed["by_feature"]["fan_out_1d"] == 0


def test_run_strict_with_identical_features_gives_no_difference(tables):
    train, validation = tables
    result = strict_minute.run_strict(
        train, validation, feature_frame(train), feature_frame(validation), resamples=20
    )
    assert result["comparison"]["f1_difference"] == 0.0
    assert result["comparison"]["ci95"] == [0.0, 0.0]
    assert result["changed_rows"]["train"]["share"] == 0.0
    assert set(result["runs"]) == {"primary", "strict_minute"}
    assert "validation_flagged" not in result["runs"]["primary"]
    assert result["runs"]["primary"]["features"] == KEPT_FEATURES


def test_run_strict_reports_a_difference_when_the_features_differ(tables):
    train, validation = tables
    zeroed = [
        feature_frame(t).with_columns(fan_in_1d=pl.lit(0), fan_out_1d=pl.lit(0))
        for t in (train, validation)
    ]
    result = strict_minute.run_strict(train, validation, *zeroed, resamples=20)
    assert result["changed_rows"]["validation"]["by_feature"]["fan_in_1d"] > 0
    comparison = result["comparison"]
    assert (comparison["first"], comparison["second"]) == ("strict_minute", "primary")
    assert comparison["ci95"][0] <= comparison["ci95"][1]


def test_build_report_runs_end_to_end_on_made_up_data(tmp_path):
    parquet, split_path, features_dir, _ = make_data(tmp_path)
    week11 = tmp_path / "week11.json"
    week11.write_text(
        json.dumps({"runs": {"without_round": {"validation": {"f1": 0.5}}}}), encoding="utf-8"
    )
    report = strict_minute.build_report(features_dir, parquet, split_path, week11)
    assert report["purpose"].startswith("Sensitivity check only")
    assert report["week11_check"]["identical"] is False
    assert report["changed_rows"]["train"]["rows"] == 300
    assert report["changed_rows"]["validation"]["rows"] == 150
    assert not np.isnan(report["comparison"]["f1_difference"])
    assert "laundering" not in json.dumps({k: v for k, v in report.items() if k != "runs"})
