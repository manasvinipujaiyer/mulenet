"""Week 18: structured flow claims, the valid paths, the retry, the filter and the freeze."""

import json

import pytest
from alertpilot_helpers import ALERT_TIME, at, pack_for, tx

from mulenet.alertpilot import filtering, fresh_score, improve, results, verify
from mulenet.alertpilot.prompt import build_messages_v3, valid_references
from mulenet.alertpilot.summary_schema import SUMMARY_SCHEMA_V2, SUMMARY_SCHEMA_V3, parse_output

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


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({}, "match"),
        ({"from_account": A, "to_account": C}, "flow_mismatch"),
        ({"amount": 41.0}, "amount_mismatch"),
        ({"currency": "Euro"}, "currency_mismatch"),
        ({"tx_index": 999}, "missing_cite"),
        ({"cites": ["tx:999"]}, "missing_cite"),
    ],
)
def test_a_structured_flow_claim(changes, reason):
    assert verify.check_claim(flow(**changes), PACK)["reason"] == reason


def reply(*claims, summary="C paid A [tx:1]. Made up [tx:100]. No cite."):
    return json.dumps({"pattern": "no clear pattern", "claims": list(claims), "summary": summary})


def test_the_v3_schema_takes_structured_flows_and_v2_does_not():
    text = reply(flow())
    assert parse_output(text, SUMMARY_SCHEMA_V3)[1] is None
    assert parse_output(text, SUMMARY_SCHEMA_V2)[1]["kind"] == "schema"
    free_text = {"type": "flow", "value": "from C to A", "cites": ["tx:1"]}
    assert parse_output(reply(free_text), SUMMARY_SCHEMA_V3)[1]["kind"] == "schema"
    count = {"type": "count", "value": "4", "cites": ["tx:1"]}
    assert parse_output(reply(count), SUMMARY_SCHEMA_V3)[1]["kind"] == "schema"


def test_every_listed_path_is_in_the_pack():
    paths = [x for x in valid_references(PACK).splitlines() if x.startswith("field:")]
    assert paths
    assert all(verify.read_cite(PACK, path)[0] for path in paths)
    assert "accounts[0].context.after has no rows" in valid_references(PACK)
    assert "Valid field paths" in build_messages_v3(PACK)[1]["content"]


def test_the_filter_keeps_supported_claims_and_their_sentences():
    draft = json.loads(reply(flow(), flow(amount=1.0, cites=["tx:100"], tx_index=100)))
    shown = filtering.filter_draft(draft, PACK)
    assert len(shown["claims"]) == 1
    assert shown["summary"] == "C paid A [tx:1]."
    assert (shown["sentences_kept"], shown["sentences_total"]) == (1, 3)


class FakeChat:
    def __init__(self, *texts):
        self.texts, self.messages = list(texts), []

    def __call__(self, messages, model, options, format="json"):
        self.messages.append(messages)
        return {"message": {"content": self.texts.pop(0)}, "done_reason": "stop"}


def first(chat):
    return improve.drafts.draft_one(PACK, chat, "m", "v3")


def test_one_retry_for_a_rejected_claim_and_never_two():
    chat = FakeChat(reply(flow(amount=1.0)), reply(flow(amount=2.0)))
    result = improve.retry_one(first(chat), PACK, chat, "m")
    assert result["retry"] == "used" and len(chat.messages) == 2
    assert result["draft"]["claims"][0]["amount"] == 2.0
    assert "amount is not the one" in chat.messages[1][-1]["content"]


def test_no_retry_when_nothing_is_rejected_or_there_are_no_claims():
    pattern = {"type": "pattern", "value": "FAN-IN", "cites": ["tx:1"]}
    for text in (reply(flow(), pattern), "not json"):
        chat = FakeChat(text)
        assert improve.retry_one(first(chat), PACK, chat, "m")["retry"] == "not needed"
        assert len(chat.messages) == 1


def test_a_broken_retry_keeps_the_first_draft_and_a_full_context_skips_it():
    chat = FakeChat(reply(flow(amount=1.0)), "not json")
    result = improve.retry_one(first(chat), PACK, chat, "m")
    assert result["retry"].startswith("failed format")
    assert result["draft"]["claims"][0]["amount"] == 1.0
    chat = FakeChat(reply(flow(amount=1.0)))
    big = {**first(chat), "prompt_tokens": 12000}
    assert improve.retry_one(big, PACK, chat, "m")["retry"].startswith("skipped")


def test_a_change_after_the_freeze_is_refused(tmp_path):
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps(improve.frozen_hashes()))
    assert improve.check_frozen(path)
    path.write_text(json.dumps({**improve.frozen_hashes(), "verify.py": "0"}))
    with pytest.raises(ValueError, match="verify.py"):
        improve.check_frozen(path)


def test_pattern_scoring_leaves_out_laundering_with_no_listed_pattern():
    key = [
        {"tx_index": 1, "is_laundering": True, "pattern_type": "CYCLE"},
        {"tx_index": 2, "is_laundering": True, "pattern_type": None},
        {"tx_index": 3, "is_laundering": False, "pattern_type": None},
    ]
    result = fresh_score.pattern_names(key, {"v3": {1: "CYCLE", 2: "STACK", 3: None}})
    assert result["laundering_with_no_listed_pattern_left_out"] == 1
    assert result["versions"]["v3"]["pattern_naming_accuracy"]["all"]["of"] == 1


def test_a_resumed_run_does_not_draft_a_saved_pack_again(tmp_path):
    pack_file = tmp_path / "alert_100.json"
    pack_file.write_text(json.dumps(PACK))
    out = tmp_path / "out"
    text = reply(flow())
    both = FakeChat(text, text)
    improve.run_packs([pack_file], out, ("v2", "v3"), chat=both, model="m")
    assert len(both.messages) == 2
    name = f"draft_{PACK['alert']['tx_index']:07d}.json"
    saved = (out / "v2" / name).read_text()
    for lost in ("v3", "v3_retry"):
        (out / lost / name).unlink()
    resumed = FakeChat(text)
    improve.run_packs([pack_file], out, ("v2", "v3"), chat=resumed, model="m")
    assert len(resumed.messages) == 1
    assert (out / "v2" / name).read_text() == saved
    assert (out / "v3_retry" / name).exists()
    idle = FakeChat()
    improve.run_packs([pack_file], out, ("v2", "v3"), chat=idle, model="m")
    assert idle.messages == []


def test_running_results_again_keeps_the_sections_added_after_it(tmp_path):
    path = tmp_path / "report.json"
    assert results.later_sections(path) == {}
    path.write_text(
        json.dumps({"versions": 1, "pattern_names": {"a": 1}, "draft_hashes": {"b": 2}})
    )
    assert results.later_sections(path) == {"pattern_names": {"a": 1}, "draft_hashes": {"b": 2}}


def test_the_filtered_measure_counts_what_it_shows_by_checking_again():
    draft = {
        "pattern": "no clear pattern",
        "claims": [flow(), flow(amount=1.0)],
        "summary": "C paid A [tx:1]. Made up [tx:100].",
    }
    found = results.filtered([{"tx_index": 100, "draft": draft}], {100: PACK})
    assert found["claims_kept"]["count"] == 1 and found["claims_kept"]["of"] == 2
    assert found["unsupported_claims_shown"] == 0
    assert found["uncheckable_claims_shown"] == 0
