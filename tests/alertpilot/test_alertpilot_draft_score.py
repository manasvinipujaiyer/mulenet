"""Scoring: the two planned measures on a hand-built key. No file and no real data."""

import pytest

from mulenet.alertpilot.draft_score import baselines, pack_transactions, score, visibility


def row(index, pattern=None):
    return {"tx_index": index, "is_laundering": pattern is not None, "pattern_type": pattern}


KEY = [row(1, "FAN-IN"), row(2, "CYCLE"), row(3, "CYCLE"), row(4), row(5), row(6)]
ANSWERS = {1: "FAN-IN", 2: "FAN-IN", 3: None, 4: "FAN-IN", 5: "no clear pattern", 6: None}


def test_a_failure_is_wrong_for_accuracy_and_no_claim_for_false_patterns():
    result = score(KEY, ANSWERS)
    accuracy, false = result["pattern_naming_accuracy"], result["false_pattern_rate"]
    assert (accuracy["all"]["count"], accuracy["all"]["of"]) == (1, 3)
    assert (accuracy["valid_drafts_only"]["count"], accuracy["valid_drafts_only"]["of"]) == (1, 2)
    assert (false["all"]["count"], false["all"]["of"]) == (1, 3)
    assert (false["valid_drafts_only"]["count"], false["valid_drafts_only"]["of"]) == (1, 2)
    assert result["laundering_by_true_pattern"]["CYCLE"]["answered"] == {
        "FAN-IN": 1,
        "format failure": 1,
    }


def test_drafts_must_cover_the_same_alerts_as_the_key():
    with pytest.raises(ValueError, match="same alerts"):
        score(KEY, {1: "FAN-IN"})


def test_a_pack_lists_the_alert_and_both_sides_of_both_accounts():
    account = {"context": {"before": [{"tx_index": 2}], "after": [{"tx_index": 3}]}}
    other = {"context": {"before": [{"tx_index": 2}], "after": []}}
    pack = {"alert": {"tx_index": 1}, "accounts": [account, other]}
    assert pack_transactions(pack) == {1, 2, 3}


def test_the_attempt_share_is_given_with_and_without_the_alert():
    key = [{**row(1, "CYCLE"), "attempt_tx_index": [1, 7, 8, 9]}, row(4)]
    result = visibility(key, {1: {1, 7, 100}})
    assert result["CYCLE"]["with_alert"]["median"] == 0.5
    assert result["CYCLE"]["without_alert"]["median"] == 0.3333
    assert result["all"]["with_alert"]["alerts"] == 1


def test_the_baselines_need_no_model():
    result = baselines(KEY)
    assert result["always_fan_in"]["pattern_naming_accuracy"]["count"] == 1
    assert result["always_most_common_true_pattern"]["pattern"] == "CYCLE"
