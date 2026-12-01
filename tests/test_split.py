"""Split and split-guard tests on tiny made-up data. None of them opens the test split."""

import json
from datetime import datetime, timedelta

import polars as pl
import pytest

from mulenet.data import load_split, scan_unlabelled
from mulenet.guards import RefusedDatasetError, TestSplitLockedError, check_split
from mulenet.runtime import sha256_file
from mulenet.split import (
    build_split,
    check_input,
    choose_split_days,
    count_per_split,
    find_boundaries,
    main,
    split_document,
)

START = datetime(2022, 9, 1)
DAY = timedelta(days=1)


@pytest.fixture(autouse=True)
def locked_test_split(monkeypatch):
    monkeypatch.delenv("MULENET_OPEN_TEST", raising=False)


def timestamps_for(daily_counts):
    """The given number of transactions on each day, the first of each at midnight."""
    return [
        START + day * DAY + timedelta(minutes=n)
        for day, count in enumerate(daily_counts)
        for n in range(count)
    ]


def write_parquet(path, timestamps, labels=None):
    labels = labels or [False] * len(timestamps)
    pl.DataFrame({"timestamp": timestamps, "is_laundering": labels}).write_parquet(path)
    return path


@pytest.mark.parametrize(
    ("daily", "expected"),
    [
        # Days 0-1 hold 6 of 10, day 2 holds 2, days 3-4 hold 2: an exact fit.
        ([3, 3, 2, 1, 1], (2, 3)),
        # No exact fit: (1, 2) has the smallest largest relative error.
        ([5, 2, 3], (1, 2)),
        # (1, 2), (1, 3) and (2, 3) all score 0.5, so the first one wins.
        ([6, 1, 2, 1], (1, 2)),
        # A day with no transactions still counts as a day.
        ([6, 0, 2, 2], (1, 3)),
    ],
)
def test_choose_split_days(daily, expected):
    assert choose_split_days(daily) == expected


@pytest.mark.parametrize("daily", [[10], [10, 1]])
def test_too_few_days_to_split(daily):
    with pytest.raises(ValueError):
        choose_split_days(daily)


def test_boundaries_and_counts(tmp_path):
    timestamps = timestamps_for([3, 3, 2, 1, 1])
    # One laundering row just before t1, one at t1, and two from t2 onwards.
    labels = [i in (5, 6, 8, 9) for i in range(len(timestamps))]
    path = write_parquet(tmp_path / "hi_small.parquet", timestamps, labels)

    boundaries = find_boundaries(path)
    assert boundaries.daily_transactions == [3, 3, 2, 1, 1]
    assert boundaries.t1 == datetime(2022, 9, 3)
    assert boundaries.t2 == datetime(2022, 9, 4)

    counts = count_per_split(pl.scan_parquet(path), boundaries.t1, boundaries.t2)
    assert counts == {
        "train": {"rows": 6, "laundering": 1},
        "validation": {"rows": 2, "laundering": 1},
        "test": {"rows": 2, "laundering": 2},
    }


def test_split_document(tmp_path):
    path = write_parquet(tmp_path / "hi_small.parquet", timestamps_for([3, 3, 2, 1, 1]))
    boundaries = find_boundaries(path)
    counts = count_per_split(pl.scan_parquet(path), boundaries.t1, boundaries.t2)
    document = split_document(boundaries, counts, {"file": "x.csv", "sha256": "0"})

    assert document["t1"] == "2022-09-03T00:00:00"
    assert document["t2"] == "2022-09-04T00:00:00"
    assert document["totals"] == {"rows": 10, "laundering": 0}
    days = {k: (v["first_day"], v["last_day"]) for k, v in document["splits"].items()}
    assert days == {"train": (0, 1), "validation": (2, 2), "test": (3, 4)}
    assert document["splits"]["train"]["share_of_rows"] == 0.6
    json.dumps(document)  # Everything must be serialisable.


def test_check_input(tmp_path):
    raw = tmp_path / "HI-Small_Trans.csv"
    raw.write_text("made-up\n")
    report = tmp_path / "load.json"
    report.write_text(json.dumps({"input_sha256": sha256_file(raw), "rows": 10}))
    assert check_input(raw, report, 10) == {"file": raw.name, "sha256": sha256_file(raw)}
    with pytest.raises(ValueError, match="row count"):
        check_input(raw, report, 9)
    raw.write_text("changed\n")
    with pytest.raises(ValueError, match="CSV differs"):
        check_input(raw, report, 10)


def test_day_windows_start_at_the_earliest_transaction(tmp_path):
    first = datetime(2022, 9, 1, 0, 30)
    timestamps = [first, first + DAY - timedelta(minutes=1), first + DAY, first + 2 * DAY]
    boundaries = find_boundaries(write_parquet(tmp_path / "hi_small.parquet", timestamps))
    assert boundaries.daily_transactions == [2, 1, 1]
    assert boundaries.t1 == datetime(2022, 9, 2, 0, 30)


def test_missing_day_is_counted_as_empty(tmp_path):
    path = write_parquet(tmp_path / "hi_small.parquet", timestamps_for([6, 0, 2, 2]))
    assert find_boundaries(path).daily_transactions == [6, 0, 2, 2]


@pytest.fixture
def split_files(tmp_path):
    parquet = write_parquet(tmp_path / "hi_small.parquet", timestamps_for([3, 3, 2, 1, 1]))
    split = tmp_path / "split_v1.json"
    split.write_text(json.dumps({"t1": "2022-09-03T00:00:00", "t2": "2022-09-04T00:00:00"}))
    return parquet, split


def test_load_split_returns_only_that_period(split_files):
    parquet, split = split_files
    train = load_split("train", parquet, split).collect()
    validation = load_split("validation", parquet, split).collect()
    assert train.height == 6
    assert train["timestamp"].max() < datetime(2022, 9, 3)
    assert validation.height == 2
    assert validation["timestamp"].min() == datetime(2022, 9, 3)
    assert validation["timestamp"].max() < datetime(2022, 9, 4)


def test_test_split_is_refused(split_files):
    with pytest.raises(TestSplitLockedError):
        load_split("test", *split_files)
    with pytest.raises(TestSplitLockedError):
        check_split("test")


def test_counting_is_refused_while_locked(tmp_path):
    # Refused before any file is opened: none of these exist.
    with pytest.raises(TestSplitLockedError):
        build_split(tmp_path / "a.parquet", tmp_path / "a.csv", tmp_path / "a.json")
    output = tmp_path / "split_v1.json"
    with pytest.raises(TestSplitLockedError):
        main(["--output", str(output)])
    assert not output.exists()


def test_counting_does_not_overwrite_an_existing_split(tmp_path):
    output = tmp_path / "split_v1.json"
    output.write_text("{}")
    with pytest.raises(SystemExit, match="only once"):
        main(["--output", str(output)])
    assert output.read_text() == "{}"


def test_unknown_split_is_refused(split_files):
    with pytest.raises(ValueError, match="Unknown split"):
        load_split("all", *split_files)


def test_unlabelled_scan_has_no_label(split_files):
    parquet, _ = split_files
    frame = scan_unlabelled(parquet).collect()
    assert "is_laundering" not in frame.columns
    assert frame.height == 10


def test_loaders_refuse_li_files(tmp_path, split_files):
    _, split = split_files
    li = tmp_path / "li_small.parquet"
    with pytest.raises(RefusedDatasetError):
        load_split("train", li, split)
    with pytest.raises(RefusedDatasetError):
        scan_unlabelled(li)
    with pytest.raises(RefusedDatasetError):
        find_boundaries(li)
