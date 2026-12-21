"""The claim checker: every rule and reason code, on a hand-built pack."""

import csv

import pytest
from alertpilot_helpers import ALERT_TIME, at, pack_for, tx

from mulenet.alertpilot import packs, verify, verify_audit
from mulenet.model import KEPT_FEATURES

A, B, C, D = "001:AAAAAAAA", "002:BBBBBBBB", "003:CCCCCCCC", "004:DDDDDDDD"
ROWS = [
    tx(100, ALERT_TIME, A, B, paid=250.0),
    tx(1, at(-30), C, A, paid=40.005),
    tx(2, at(-5), A, D, paid=1000.0, currency="Euro"),
    tx(3, at(90), B, D, paid=75.5),
]
PACK = pack_for(ROWS)
ALERT = "field:alert.amount_paid"


def row_path(tx_index):
    for a, account in enumerate(PACK["accounts"]):
        for side in ("before", "after"):
            for n, row in enumerate(account["context"][side]):
                if row["tx_index"] == tx_index:
                    return f"accounts[{a}].context.{side}[{n}]"
    raise AssertionError(tx_index)


def check(kind, value, *cites):
    result = verify.check_claim({"type": kind, "value": value, "cites": list(cites)}, PACK)
    return result["verdict"], result["reason"]


OK = ("supported", "match")
UNPARSED = ("uncheckable", "unparsed")


@pytest.mark.parametrize("cite", ["tx:999", "field:alert.nothing", "field:accounts[5].counts"])
def test_one_missing_cite_makes_any_claim_unsupported(cite):
    assert check("amount", 250, ALERT, cite) == ("unsupported", "missing_cite")
    assert check("pattern", "FAN-IN", cite) == ("unsupported", "missing_cite")


def test_a_pattern_claim_is_uncheckable():
    assert check("pattern", "FAN-IN", "tx:100") == ("uncheckable", "pattern")


@pytest.mark.parametrize("value", [250, 250.0, "250.00"])
def test_amount_forms(value):
    assert check("amount", value, "tx:100") == OK


def test_a_currency_name_before_or_after_the_number():
    assert check("amount", "Euro 1000", "tx:2") == OK
    assert check("amount", "1000 Euros", "tx:2") == OK
    assert check("amount", "EUR 1000", "tx:2") == UNPARSED


def test_amount_currency_rounding_and_near_misses():
    assert check("amount", "1,000.00 Euro", "tx:2") == OK
    assert check("amount", "1000 Yen", "tx:2") == ("unsupported", "currency_mismatch")
    assert check("amount", 40.01, "tx:1") == OK  # 40.005 rounds half up
    assert check("amount", 40.02, "tx:1") == ("unsupported", "amount_mismatch")
    near = verify.check_claim({"type": "amount", "value": 251, "cites": [ALERT]}, PACK)
    assert near["near_miss"] and near["verdict"] == "unsupported" and near["no_currency"]
    far = verify.check_claim({"type": "amount", "value": 300, "cites": [ALERT]}, PACK)
    assert not far["near_miss"]
    assert check("amount", 250, "field:alert.score") == ("unsupported", "no_cited_row")
    assert check("amount", "about 250", "tx:100") == UNPARSED


def test_amount_against_a_cited_total():
    total = "field:accounts[0].counts.total_out_by_currency.Euro"
    assert check("amount", "1000 Euro", total) == OK


def test_time():
    assert check("time", "2022-09-07 11:30", "tx:1") == OK
    assert check("time", "2022-09-07T11:31:00", "tx:1") == ("unsupported", "time_mismatch")
    assert check("time", "within 1 hour", "tx:1", "tx:2") == OK
    assert check("time", "within 10 minutes before the alert", "tx:1") == (
        "unsupported",
        "time_mismatch",
    )
    assert check("time", "30 minutes before the alert", "tx:1") == OK
    assert check("time", -30, "tx:1") == OK
    assert check("time", 30, "tx:1") == ("unsupported", "time_mismatch")
    assert check("time", "within 5 minutes", "tx:100") == ("unsupported", "no_cited_row")
    assert check("time", "on 7 September", "tx:1") == UNPARSED


def test_time_within_sides_hours_and_since_last_in():
    assert check("time", "within 2 hours after the alert", "tx:3") == OK
    assert check("time", "within 1 hour of the alert", "tx:3") == ("unsupported", "time_mismatch")
    assert check("time", "2 hours before the alert", "tx:1") == ("unsupported", "time_mismatch")


def test_time_since_last_in():
    features = {**dict.fromkeys(KEPT_FEATURES, 1.0), "minutes_since_last_in": 10.0}
    pack = pack_for(ROWS, features=features)

    def since(value):
        cites = ["field:alert.features.minutes_since_last_in"]
        result = verify.check_claim({"type": "time", "value": value, "cites": cites}, pack)
        return result["verdict"], result["reason"]

    assert since(10) == OK
    assert since("10 minutes before the alert") == OK
    assert since(11) == ("unsupported", "time_mismatch")
    # The known limit in the doc: an after-alert offset also matches.
    assert since("10 minutes after the alert") == OK


@pytest.mark.parametrize(
    "path",
    [
        "accounts[0].window.transactions",
        "accounts[0].counts.self_transfers.count",
        "accounts[0].left_out.before",
        "alert.features.fan_in_1d",
        "alert.features.fan_out_7d",
    ],
)
def test_every_kind_of_count_field(path):
    number = int(verify.resolve(PACK, path))
    assert check("count", number, f"field:{path}") == OK
    assert check("count", number + 1, f"field:{path}") == ("unsupported", "count_mismatch")


def test_a_cited_list_cites_its_rows_and_an_account_or_feature_cites_none():
    path = "accounts[0].context.before"
    assert check("count", len(verify.resolve(PACK, path)), f"field:{path}") == OK
    for cite in ("field:accounts[0]", "field:alert.features"):
        assert check("flow", f"from {A} to {B}", cite) == ("unsupported", "no_cited_row")


def test_account():
    assert check("account", C, "tx:1") == OK
    assert check("account", A, "field:accounts[0].account_key") == OK
    assert check("account", D, "tx:1") == ("unsupported", "account_mismatch")
    assert check("account", A, "field:alert.score") == ("unsupported", "no_cited_row")
    assert check("account", "the sender", "tx:1") == UNPARSED


def test_count():
    field = "field:accounts[0].counts.distinct_counterparties_out"
    assert check("count", 1, field) == OK
    assert check("count", "1 distinct account", field) == OK
    assert check("count", 9, field) == ("unsupported", "count_mismatch")
    assert check("count", "2 transactions", "tx:1", "tx:2", "tx:2") == OK
    assert check("count", 3, "tx:1", "tx:2") == ("unsupported", "count_mismatch")
    assert check("count", "2 accounts", "tx:1", "tx:2") == UNPARSED
    assert check("count", 2, "field:alert.score") == ("unsupported", "no_cited_row")
    assert check("count", "several", "tx:1") == UNPARSED


@pytest.mark.parametrize(
    "value", [f"from {C} to {A}", f"{C} sent 40 to {A}", f"{A} received from {C}", f"{C} -> {A}"]
)
def test_flow_forms(value):
    assert check("flow", value, "tx:1") == OK


def test_flow_direction_and_unclear_values():
    assert check("flow", f"{A} sent to {C}", "tx:1") == ("unsupported", "flow_mismatch")
    assert check("flow", f"to {A}", "tx:1") == OK
    assert check("flow", f"to {C}", "tx:1") == ("unsupported", "flow_mismatch")
    assert check("flow", f"from {C} to {A}", "field:alert.score") == ("unsupported", "no_cited_row")
    for value in ("250 out before the alert", f"{C} did not pay {A}", f"{C} and {A}"):
        assert check("flow", value, "tx:1") == UNPARSED


def test_after_alert_rows_and_sentences():
    claim = {"type": "amount", "value": 75.5, "cites": ["tx:3"]}
    assert verify.check_claim(claim, PACK)["cites_after_row"]
    assert not verify.check_claim({**claim, "cites": ["tx:1"]}, PACK)["cites_after_row"]
    text = (
        "B had already paid D [tx:3]. B paid D later [tx:3]. A was paid before the alert [tx:1]. "
        f"Bad cite [tx:999]. Late cite. [field:{row_path(3)}.amount_paid] Odd [tx:1, tx:2]."
    )
    result = verify.check_summary(text, PACK)
    assert [f["phrase"] for f in result["flagged"]] == ["already"]
    assert (result["citations"], result["missing"], result["after_full_stop"]) == (6, 2, 1)


def test_the_checker_reads_the_packs_the_builder_writes():
    assert verify.PACKS_DIR == packs.PACKS_DIR


def records():
    claims = [
        {"type": "amount", "value": 250, "cites": [ALERT]},
        {"type": "amount", "value": 999, "cites": [ALERT]},
        {"type": "pattern", "value": "FAN-IN", "cites": ["tx:100"]},
    ] * 3
    draft = {"claims": claims, "summary": "A paid B [tx:100]."}
    return [{"tx_index": 100, "draft": draft}, {"tx_index": 101, "draft": None}]


def test_the_report_counts_and_rates():
    result = verify.summarise(records(), {100: PACK})
    assert result["drafts"] == {"all": 2, "valid": 1, "failures": 1}
    assert result["overall"]["claims"] == 9
    assert result["overall"]["unsupported_of_checkable"]["rate"] == 0.5
    assert result["overall"]["uncheckable"]["count"] == 3
    assert result["drafts_with_an_unsupported_claim"]["count"] == 1
    assert result["by_type"]["flow"]["claims"] == 0


def test_the_audit_sample_is_fixed_stratified_and_keeps_marks(tmp_path):
    claims = verify_audit.all_claims(records(), {100: PACK})
    chosen = verify_audit.draw(claims, size=6)
    assert chosen == verify_audit.draw(claims, size=6)
    verdicts = sorted(claims[i]["checked"]["verdict"] for i in chosen)
    assert verdicts == ["supported"] * 2 + ["uncheckable"] * 2 + ["unsupported"] * 2
    path = tmp_path / "sample.csv"
    verify_audit.write_sample(claims, path)
    rows = verify_audit.read_sample(path)
    assert all(row["my_mark"] == "" for row in rows)
    with pytest.raises(ValueError, match="Unmarked"):
        verify_audit.agreement(rows, claims)
    for row in rows:
        row["my_mark"] = "supported"
    result = verify_audit.agreement(rows, claims)
    assert result["auditor"] == verify_audit.AUDITOR
    assert result["agreement"]["count"] == 3 and len(result["disagreements"]) == 6
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, verify_audit.COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(FileExistsError):
        verify_audit.write_sample(claims, path)
