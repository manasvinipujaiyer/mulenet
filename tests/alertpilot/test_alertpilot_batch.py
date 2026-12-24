"""Week 19: the saved-model scorer, the test packs, the batch checks, the measures and the audit."""

import csv
import json
from datetime import date, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest
from alertpilot_helpers import ALERT_TIME, at, pack_for, tx

from mulenet.alertpilot import batch, batch_audit, batch_measure, batch_packs
from mulenet.alertpilot.scoring import HashMismatch
from mulenet.model import KEPT_FEATURES
from mulenet.runtime import sha256_file

A, B, C = "001:AAAAAAAA", "002:BBBBBBBB", "003:CCCCCCCC"
PACK = pack_for([tx(100, ALERT_TIME, A, B, paid=250.0), tx(1, at(-30), C, A, paid=40.0)])


def flow(**changes):
    claim = {
        "type": "flow",
        "from_account": C,
        "to_account": A,
        "amount": 40.0,
        "currency": "USD",
        "tx_index": 1,
        "cites": ["tx:1"],
    }
    return {**claim, **changes}


def tiny_model(path: Path) -> lgb.Booster:
    rng = np.random.default_rng(0)
    x = rng.random((60, len(KEPT_FEATURES)))
    params = {"objective": "binary", "verbose": -1, "num_leaves": 4, "min_data_in_leaf": 5}
    booster = lgb.train(params, lgb.Dataset(x, (x[:, 0] > 0.5).astype(int)), num_boost_round=3)
    booster.save_model(str(path))
    return booster


def test_a_model_file_with_the_wrong_hash_is_refused(tmp_path):
    path = tmp_path / "model.txt"
    tiny_model(path)
    found = sha256_file(path)
    assert batch_packs.check_model_file(path, found) == found
    with pytest.raises(HashMismatch, match="Stop and tell the project owner"):
        batch_packs.check_model_file(path, "0" * 64)


def test_the_saved_model_scores_a_table(tmp_path):
    path = tmp_path / "model.txt"
    booster = tiny_model(path)
    rng = np.random.default_rng(1)
    table = pl.DataFrame(
        {"tx_index": [1, 2, 3], **{name: rng.random(3).tolist() for name in KEPT_FEATURES}}
    )
    scored = batch_packs.score_table(lgb.Booster(model_file=str(path)), table)
    expected = booster.predict(table.select(KEPT_FEATURES).to_numpy())
    assert scored["score"].to_list() == pytest.approx(expected.tolist())


def test_alerts_are_the_top_of_each_chosen_day_with_ties_by_tx_index():
    stamps = [datetime(2022, 9, d, 12) for d in (9, 9, 9, 10, 10, 11)]
    scored = pl.DataFrame(
        {
            "tx_index": [5, 3, 4, 8, 9, 10],
            "timestamp": stamps,
            "score": [0.9, 0.9, 0.1, 0.5, 0.7, 0.99],
        }
    )
    days = (date(2022, 9, 9), date(2022, 9, 10))
    alerts = batch_packs.rank_alerts(scored, days, 2)
    assert alerts["tx_index"].to_list() == [3, 5, 9, 8]
    assert alerts["rank"].to_list() == [1, 2, 1, 2]
    assert batch_packs.rank_alerts(scored, None, 2).height == 5


def test_the_dry_run_never_writes_into_the_development_packs():
    assert batch_packs.PERIODS["validation"]["packs_dir"] != "data/alertpilot/packs_validation"
    assert batch_packs.PERIODS["validation"]["days"] is None
    assert batch_packs.PERIODS["test"]["days"] == (date(2022, 9, 9), date(2022, 9, 10))
    assert batch_packs.PERIODS["test"]["model"] == "headline"


def test_packs_say_which_split_they_are_from():
    packs = batch_packs.label_split([{"split": "validation"}, {"split": "validation"}], "test")
    assert [p["split"] for p in packs] == ["test", "test"]


def test_two_pack_folders_are_compared_byte_for_byte(tmp_path):
    one, two = tmp_path / "one", tmp_path / "two"
    for folder in (one, two):
        folder.mkdir()
        (folder / "alert_1.json").write_text("{}")
    assert batch_packs.compare_dirs(one, two)["identical"]
    (two / "alert_1.json").write_text("{ }")
    (two / "alert_2.json").write_text("{}")
    found = batch_packs.compare_dirs(one, two)
    assert not found["identical"]
    assert found["different"] == ["alert_1.json"] and found["only_reference"] == ["alert_2.json"]
    assert not batch_packs.compare_dirs(tmp_path / "none", tmp_path / "none")["identical"]


def test_the_packs_code_reads_no_label_or_pattern():
    source = Path(batch_packs.__file__).read_text(encoding="utf-8")
    for word in ("is_laundering", "load_split", "build_patterns", "match_patterns", "answer_key"):
        assert word not in source


WEEK18 = {
    "run": {
        "model": {"tag": "m", "digest": "d", "quantization": "q", "parameter_size": "3B"},
        "settings": {"temperature": 0, "seed": 0, "server_environment": {"X": "1"}},
    }
}
FACTS = {"tag": "m", "digest": "d", "quantization": "q", "parameter_size": "3B"}


def test_the_batch_refuses_a_model_or_setting_that_is_not_the_week_18_one():
    options, environment = {"temperature": 0, "seed": 0}, {"X": "1"}
    batch.check_setup(WEEK18, FACTS, options, environment)
    with pytest.raises(ValueError, match="digest"):
        batch.check_setup(WEEK18, {**FACTS, "digest": "other"}, options, environment)
    with pytest.raises(ValueError, match="temperature"):
        batch.check_setup(WEEK18, FACTS, {**options, "temperature": 1}, environment)
    with pytest.raises(ValueError, match="environment"):
        batch.check_setup(WEEK18, FACTS, options, {"X": "2"})


def test_the_batch_wants_exactly_the_test_packs():
    test_pack = {**PACK, "split": "test"}
    batch.check_packs([test_pack], expected=1)
    with pytest.raises(ValueError, match="Expected 2"):
        batch.check_packs([test_pack], expected=2)
    with pytest.raises(ValueError, match="not a test-period"):
        batch.check_packs([PACK], expected=1)
    with pytest.raises(ValueError, match="more than one"):
        batch.check_packs([test_pack, test_pack], expected=2)


def test_a_second_run_must_be_a_resume(tmp_path):
    batch.refuse_rerun(tmp_path, resume=False)
    (tmp_path / "v2").mkdir()
    (tmp_path / "v2" / "draft_0000100.json").write_text("{}")
    with pytest.raises(FileExistsError, match="--resume"):
        batch.refuse_rerun(tmp_path, resume=False)
    batch.refuse_rerun(tmp_path, resume=True)


def test_only_test_packs_are_measured(tmp_path):
    (tmp_path / "alert_0000100.json").write_text(json.dumps(PACK))
    with pytest.raises(ValueError, match="test-period"):
        batch_measure.load_test_packs(tmp_path)
    (tmp_path / "alert_0000100.json").write_text(json.dumps({**PACK, "split": "test"}))
    assert set(batch_measure.load_test_packs(tmp_path)) == {100}


def test_the_laundering_counts_must_equal_the_test_results():
    key = [
        {"day": "2022-09-09", "is_laundering": True},
        {"day": "2022-09-09", "is_laundering": True},
        {"day": "2022-09-09", "is_laundering": False},
        {"day": "2022-09-10", "is_laundering": True},
    ]
    expected = {"2022-09-09": {"caught": 2}, "2022-09-10": {"caught": 1}}
    assert batch_measure.laundering_check(key, expected)["match"]
    wrong = {**expected, "2022-09-10": {"caught": 2}}
    assert not batch_measure.laundering_check(key, wrong)["match"]
    extra = [*key, {"day": "2022-09-11", "is_laundering": False}]
    assert batch_measure.laundering_check(extra, expected)["days_not_in_the_results"] == [
        "2022-09-11"
    ]


def key_rows():
    rows = [
        {"tx_index": 1, "is_laundering": True, "pattern_type": "FAN-IN", "attempt_id": 0},
        {"tx_index": 2, "is_laundering": True, "pattern_type": "FAN-IN", "attempt_id": 0},
        {"tx_index": 3, "is_laundering": True, "pattern_type": "STACK", "attempt_id": 1},
    ]
    return rows + [
        {"tx_index": n, "is_laundering": False, "pattern_type": None, "attempt_id": None}
        for n in (4, 5, 6)
    ]


def test_the_bootstrap_resamples_attempts_and_is_repeatable():
    none = "no clear pattern"
    right = {1: "FAN-IN", 2: "FAN-IN", 3: "STACK", 4: none, 5: None, 6: none}
    found = batch_measure.bootstrap(key_rows(), right)
    assert found["attempts"] == 2 and found["non_laundering_alerts"] == 3
    assert found["accuracy_ci95"] == [1.0, 1.0]
    assert found == batch_measure.bootstrap(key_rows(), right)
    assert batch_measure.bootstrap(key_rows(), right, valid_only=True)["non_laundering_alerts"] == 2
    wrong = {**right, 1: "STACK", 4: "FAN-IN", 6: "FAN-IN"}
    found = batch_measure.bootstrap(key_rows(), wrong)
    low, high = found["false_pattern_rate_ci95"]
    assert 0 <= low <= high <= 1
    assert found["accuracy_ci95"][0] < 1.0


def records():
    draft = {
        "pattern": "no clear pattern",
        "claims": [flow(), flow(amount=1.0), flow()],
        "summary": "C paid A [tx:1].",
    }
    return [{"tx_index": 100, "draft": draft}, {"tx_index": 200, "draft": None}]


def test_the_audit_samples_only_claims_the_filter_keeps_and_hides_the_checker(tmp_path):
    claims = batch_audit.kept_claims(records(), {100: PACK, 200: PACK})
    assert sorted(claims) == ["100-0", "100-2"]
    path = tmp_path / "sample.csv"
    assert batch_audit.write_sample(claims, path) == 2
    text = path.read_text(encoding="utf-8")
    assert "checker" not in text and "verdict" not in text
    rows = batch_audit.read_sample(path)
    assert {r["id"] for r in rows} == {"100-0", "100-2"}
    assert "from_account" in rows[0]["value"] and "tx:1" in rows[0]["cites"]
    assert batch_audit.draw(claims) == batch_audit.draw(claims)


def test_the_audit_reports_agreement_and_every_disagreement(tmp_path):
    claims = batch_audit.kept_claims(records(), {100: PACK, 200: PACK})
    path = tmp_path / "sample.csv"
    batch_audit.write_sample(claims, path)
    rows = batch_audit.read_sample(path)
    rows[0]["my_mark"], rows[1]["my_mark"] = "supported", "unsupported"
    rows[1]["my_note"] = "wrong sender"
    found = batch_audit.agreement(rows, claims)
    assert found["agreement"]["count"] == 1 and found["agreement"]["of"] == 2
    [one] = found["disagreements"]
    assert one["mark"] == "unsupported" and one["checker"] == "supported"
    assert one["note"] == "wrong sender"
    rows[0]["my_mark"] = ""
    with pytest.raises(ValueError, match="Not marked"):
        batch_audit.agreement(rows, claims)
    rows[0]["my_mark"] = "supported"
    with pytest.raises(ValueError, match="not the sample"):
        batch_audit.agreement(rows[:1], claims)


def test_marked_audit_files_are_not_overwritten(tmp_path):
    claims = batch_audit.kept_claims(records(), {100: PACK, 200: PACK})
    path = tmp_path / "sample.csv"
    batch_audit.write_sample(claims, path)
    rows = batch_audit.read_sample(path)
    rows[0]["my_mark"] = "supported"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=batch_audit.COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(FileExistsError, match="holds marks"):
        batch_audit.write_sample(claims, path)
