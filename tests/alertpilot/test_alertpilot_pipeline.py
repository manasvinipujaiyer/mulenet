"""Refit, hash check, scoring and pack files on a small made-up dataset. No real data."""

import builtins
import copy
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from alertpilot_helpers import alert_row, pack_for

from mulenet import patterns
from mulenet.alertpilot import packs, scoring
from mulenet.alertpilot.schema import validate_pack
from mulenet.features import FEATURE_COLUMNS, compute_features

T1, T2 = datetime(2022, 9, 7), datetime(2022, 9, 9)
CATEGORICAL = ("receiving_currency", "payment_currency", "payment_format")


@pytest.fixture
def dataset(tmp_path):
    """Eight days of 120 transactions among ten accounts, split like the real data."""
    rng = np.random.default_rng(1)
    rows = []
    for day in range(1, 9):
        for minute in range(120):
            sender, receiver = (int(v) for v in rng.integers(0, 10, 2))
            index = len(rows)
            rows.append(
                {
                    "tx_index": index,
                    "timestamp": datetime(2022, 9, day, minute // 60, minute % 60),
                    "from_bank": "001",
                    "from_account": f"S{sender}",
                    "from_account_key": f"001|S{sender}",
                    "to_bank": "001",
                    "to_account": f"S{receiver}",
                    "to_account_key": f"001|S{receiver}",
                    "amount_received": float(minute + 1),
                    "receiving_currency": "USD",
                    "amount_paid": float(minute + 1),
                    "payment_currency": "USD",
                    "payment_format": "ACH",
                    # Labels are present in the file, so a leak into a pack would show.
                    "is_laundering": minute % 11 == 0,
                    "csv_row": index,
                }
            )
    table = pl.DataFrame(rows).with_columns(pl.col(*CATEGORICAL).cast(pl.Categorical))
    parquet = tmp_path / "hi_small.parquet"
    table.write_parquet(parquet)
    features = compute_features(table).select("tx_index", *FEATURE_COLUMNS)
    folder = tmp_path / "features"
    folder.mkdir()
    train = table.filter(pl.col("timestamp") < T1)["tx_index"]
    in_train = pl.col("tx_index").is_in(train.implode())
    features.filter(in_train).write_parquet(folder / "train.parquet")
    features.filter(~in_train).write_parquet(folder / "validation.parquet")
    split = tmp_path / "split.json"
    split.write_text(
        json.dumps(
            {
                "anchor": "2022-09-01T00:00:00",
                "t1": T1.isoformat(),
                "t2": T2.isoformat(),
                "splits": {
                    "train": {"rows": train.len()},
                    "validation": {"rows": table.height - train.len()},
                    "test": {"rows": 0},
                },
            }
        )
    )
    return {"parquet": parquet, "split": split, "features": folder, "tmp": tmp_path}


def results_with(path, sha256):
    path.write_text(
        json.dumps(
            {"models": {"second": {"model_files": {"primary": {"seed_0": {"sha256": sha256}}}}}}
        )
    )
    return path


def paths(dataset, results, name="run"):
    folder = dataset["tmp"] / name
    return {
        "parquet_path": dataset["parquet"],
        "split_path": dataset["split"],
        "features_dir": dataset["features"],
        "results_path": results,
        "model_path": folder / "model.txt",
        "packs_dir": folder / "packs",
        "report_path": folder / "report.json",
    }


def frozen(dataset):
    """The hash a correct refit gives, as the test run would have recorded it."""
    *_, info = scoring.refit(
        dataset["parquet"], dataset["split"], dataset["features"], dataset["tmp"] / "first.txt"
    )
    return info["sha256"]


def test_refit_is_deterministic_and_a_matching_hash_builds_every_pack(dataset):
    results = results_with(dataset["tmp"] / "results.json", frozen(dataset))
    arguments = paths(dataset, results)
    report = packs.run(**arguments)
    files = sorted(arguments["packs_dir"].glob("alert_*.json"))
    # 120 validation rows on each of two days, 100 alerts per day.
    assert len(files) == report["packs"] == 200
    assert report["model_check"]["match"] is True
    assert report["packs_by_day"] == {"2022-09-07": 100, "2022-09-08": 100}
    assert set(report["context_rows_per_pack"]) == {"min", "median", "max"}
    assert report["run"]["above_limit"] is False
    for file in files:
        pack = json.loads(file.read_text(encoding="utf-8"))
        validate_pack(pack)
        assert pack["rules"]["model_sha256"] == report["model_check"]["refit_sha256"]
        # Only validation rows are alerts, and nothing in a pack is from t2 or later.
        assert T1.isoformat() <= pack["alert"]["timestamp"] < T2.isoformat()
        for account in pack["accounts"]:
            for row in account["context"]["before"] + account["context"]["after"]:
                assert row["timestamp"] < T2.isoformat()


def test_ranks_run_from_1_per_day_by_score(dataset):
    arguments = paths(dataset, results_with(dataset["tmp"] / "r.json", frozen(dataset)))
    packs.run(**arguments)
    by_day = {}
    for file in sorted(arguments["packs_dir"].glob("alert_*.json")):
        alert = json.loads(file.read_text(encoding="utf-8"))["alert"]
        by_day.setdefault(alert["day"], []).append((alert["rank"], alert["score"]))
    for ranked in by_day.values():
        ranked.sort()
        assert [r for r, _ in ranked] == list(range(1, 101))
        assert [s for _, s in ranked] == sorted((s for _, s in ranked), reverse=True)


def test_a_hash_mismatch_stops_before_anything_is_scored_or_written(dataset):
    arguments = paths(dataset, results_with(dataset["tmp"] / "r.json", "f" * 64))
    with pytest.raises(scoring.HashMismatch, match="Stop and tell the project owner"):
        packs.run(**arguments)
    assert not arguments["packs_dir"].exists()
    assert not arguments["report_path"].exists()


def test_the_command_exits_with_an_error_on_a_mismatch(dataset, monkeypatch, capsys):
    def mismatch(*args, **kwargs):
        raise scoring.HashMismatch("The refit second model has SHA-256 x, not y.")

    monkeypatch.setattr(packs, "run", mismatch)
    with pytest.raises(SystemExit) as stopped:
        packs.main([])
    assert stopped.value.code == 1
    assert "not y" in capsys.readouterr().err


def test_pipeline_packs_and_report_hold_no_label_or_pattern(dataset):
    arguments = paths(dataset, results_with(dataset["tmp"] / "r.json", frozen(dataset)))
    packs.run(**arguments)
    texts = [f.read_text(encoding="utf-8") for f in arguments["packs_dir"].glob("alert_*.json")]
    texts.append(arguments["report_path"].read_text(encoding="utf-8"))
    for text in texts:
        assert not any(w in text.lower() for w in ("laundering", "label", "pattern", "attempt"))


def test_rerunning_replaces_the_old_packs(dataset):
    arguments = paths(dataset, results_with(dataset["tmp"] / "r.json", frozen(dataset)))
    stale = arguments["packs_dir"] / "alert_0000001.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("{}")
    packs.run(**arguments)
    assert not stale.exists()
    assert len(list(arguments["packs_dir"].glob("alert_*.json"))) == 200


def test_the_pack_command_reads_train_labels_only_and_opens_no_pattern_file(dataset, monkeypatch):
    requested, scanned = [], []
    real_load, real_scan = scoring.load_split, packs.scan_history

    def recording_load(split, *args, **kwargs):
        requested.append(split)
        return real_load(split, *args, **kwargs)

    def checked_scan(*args, **kwargs):
        frame = real_scan(*args, **kwargs)
        scanned.append(frame.collect_schema().names())
        return frame

    opened = []
    real_read_text, real_open = Path.read_text, Path.open

    def reading(self, *args, **kwargs):
        opened.append(self.name)
        return real_read_text(self, *args, **kwargs)

    def opening(self, *args, **kwargs):
        opened.append(self.name)
        return real_open(self, *args, **kwargs)

    real_builtin_open = builtins.open

    def builtin_open(file, *args, **kwargs):
        if isinstance(file, str | os.PathLike):
            opened.append(Path(file).name)
        return real_builtin_open(file, *args, **kwargs)

    def refuse(*args, **kwargs):
        raise AssertionError("the pack command must not call MuleNet's pattern code")

    monkeypatch.setattr(scoring, "load_split", recording_load)
    monkeypatch.setattr(packs, "scan_history", checked_scan)
    monkeypatch.setattr(Path, "read_text", reading)
    monkeypatch.setattr(Path, "open", opening)
    monkeypatch.setattr(builtins, "open", builtin_open)
    # The real pattern reader opens the file with the builtin open, so it is refused by name too.
    monkeypatch.setattr(patterns, "build_patterns", refuse)
    monkeypatch.setattr(patterns, "parse_patterns", refuse)
    arguments = paths(dataset, results_with(dataset["tmp"] / "r.json", frozen(dataset)))
    requested.clear()  # Ignore the loads made to compute the expected hash above.
    packs.run(**arguments)
    # Labels are read for the training rows only, to fit. Validation labels are never loaded.
    assert requested == ["train"]
    assert scanned and all("is_laundering" not in names for names in scanned)
    # No pattern file is opened by any route, and MuleNet's pattern code is never called.
    assert not [name for name in opened if "pattern" in name.lower()]


def test_a_failing_pack_leaves_the_old_packs_in_place(tmp_path):
    folder = tmp_path / "packs"
    old = pack_for([alert_row()])
    packs.write_packs([old], folder)
    newer = copy.deepcopy(old)
    newer["alert"]["tx_index"] = 101
    bad = {"schema_version": "not a number"}
    # A valid pack followed by a bad one: nothing is removed or written.
    with pytest.raises(ValueError, match="does not match the schema"):
        packs.write_packs([newer, bad], folder)
    assert sorted(p.name for p in folder.glob("alert_*.json")) == ["alert_0000100.json"]
