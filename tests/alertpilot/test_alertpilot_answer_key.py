"""The answer key joins labels and patterns to the alerts, and its report holds counts only."""

import json

import polars as pl
import pytest

from mulenet.alertpilot import answer_key


def alerts():
    return pl.DataFrame(
        {
            "tx_index": [1, 2, 3, 4],
            "day": ["2022-09-07", "2022-09-07", "2022-09-08", "2022-09-08"],
            "rank": [1, 2, 1, 2],
        }
    )


def labels():
    return pl.DataFrame({"tx_index": [1, 2, 3, 4, 5], "is_laundering": [1, 0, 1, 1, 1]}).cast(
        {"is_laundering": pl.Boolean}
    )


def membership():
    return pl.DataFrame(
        {
            "tx_index": [1, 3],
            "attempt_id": [10, 11],
            "pattern_type": ["CYCLE", "STACK"],
            "attempt_cut_off": [False, False],
        }
    )


def test_each_alert_gets_its_label_pattern_and_attempt():
    key = answer_key.build_key(alerts(), labels(), membership())
    rows = {r["tx_index"]: r for r in key.to_dicts()}
    assert rows[1]["is_laundering"] is True and rows[1]["pattern_type"] == "CYCLE"
    assert rows[1]["attempt_id"] == 10
    assert rows[2]["is_laundering"] is False and rows[2]["pattern_type"] is None
    # Laundering with no listed pattern has a label and no pattern.
    assert rows[4]["is_laundering"] is True and rows[4]["pattern_type"] is None
    assert key["tx_index"].to_list() == [1, 2, 3, 4]


def test_an_alert_outside_validation_or_in_two_attempts_is_refused():
    outside = alerts().vstack(pl.DataFrame({"tx_index": [99], "day": ["x"], "rank": [3]}))
    with pytest.raises(ValueError, match="not validation"):
        answer_key.build_key(outside, labels(), membership())
    twice = pl.concat([membership(), membership().head(1)])
    with pytest.raises(ValueError, match="more than one attempt"):
        answer_key.build_key(alerts(), labels(), twice)


def test_the_report_holds_counts_only():
    key = answer_key.build_key(alerts(), labels(), membership())
    report = answer_key.summarise(key, 1.0)
    assert report["alerts"] == 4
    assert report["laundering"] == 3
    assert report["laundering_in_a_listed_pattern"] == 2
    assert report["laundering_in_no_listed_pattern"] == 1
    assert report["not_laundering_but_in_a_pattern"] == 0
    assert report["by_day"] == {
        "2022-09-07": {"alerts": 2, "laundering": 1},
        "2022-09-08": {"alerts": 2, "laundering": 2},
    }
    assert report["laundering_by_pattern_type"] == {"CYCLE": 1, "STACK": 1}
    assert report["distinct_attempts"] == 2
    text = json.dumps(report)
    assert "tx_index" not in text and "001|" not in text


def test_alerts_are_read_from_the_written_packs(tmp_path):
    for index, day, rank in [(7, "2022-09-07", 1), (8, "2022-09-08", 1)]:
        (tmp_path / f"alert_{index:07d}.json").write_text(
            json.dumps({"alert": {"tx_index": index, "day": day, "rank": rank, "x": 1}})
        )
    read = answer_key.read_alerts(tmp_path)
    assert read.columns == ["tx_index", "day", "rank"]
    assert read["tx_index"].to_list() == [7, 8]
    with pytest.raises(FileNotFoundError):
        answer_key.read_alerts(tmp_path / "empty")
