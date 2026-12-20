"""Evidence-pack rules on hand-built data: windows, caps, the t2 cut, ties and counts."""

from datetime import datetime

import polars as pl
import pytest
from alertpilot_helpers import (
    ALERT_TIME,
    T2,
    alert_row,
    at,
    ids,
    minutes,
    pack_for,
    tx,
)

from mulenet.alertpilot import packs
from mulenet.alertpilot.scoring import top_alerts


def sender(pack):
    return pack["accounts"][0]


def receiver(pack):
    return pack["accounts"][1]


def test_window_runs_24_hours_each_way_with_both_ends_included():
    rows = [
        alert_row(),
        tx(1, at(-1440), "X", "A"),  # exactly 24 hours before: in
        tx(2, at(-1441), "X", "A"),  # one minute too early: out
        tx(3, at(1440), "A", "Y"),  # exactly 24 hours after: in
        tx(4, at(1441), "A", "Y"),  # one minute too late: out
        tx(5, at(1), "P", "Q"),  # not an account of the alert
    ]
    account = sender(pack_for(rows))
    assert ids(account["context"]["before"]) == [1]
    assert ids(account["context"]["after"]) == [3]
    assert minutes(account["context"]["before"]) == [-1440]
    assert minutes(account["context"]["after"]) == [1440]
    assert account["window"]["transactions"] == 2
    assert account["window"]["start"] == at(-1440).isoformat()
    assert account["window"]["end"] == at(1440).isoformat()
    assert account["window"]["cut_at_t2"] is False
    assert receiver(pack_for(rows))["window"]["transactions"] == 0


def test_cap_is_per_side_nearest_first_and_records_what_was_left_out():
    rows = [alert_row()]
    rows += [tx(1000 + i, at(-i), "A", f"C{i}") for i in range(1, 31)]  # 30 before
    rows += [tx(2000 + i, at(i), f"D{i}", "A") for i in range(1, 29)]  # 28 after
    account = sender(pack_for(rows, cap=25))
    before, after = account["context"]["before"], account["context"]["after"]
    assert len(before) == len(after) == 25
    assert minutes(before) == [-i for i in range(1, 26)]
    assert minutes(after) == list(range(1, 26))
    assert account["left_out"] == {"before": 5, "after": 3}
    # The counts cover the whole window, not only the rows kept.
    assert account["window"]["transactions"] == 58
    assert account["counts"]["distinct_counterparties_out"] == 30
    assert account["counts"]["distinct_counterparties_in"] == 28


def test_a_side_under_the_cap_loses_nothing():
    rows = [alert_row()] + [tx(1 + i, at(-i), "A", "C") for i in range(1, 4)]
    account = sender(pack_for(rows, cap=25))
    assert len(account["context"]["before"]) == 3
    assert account["left_out"] == {"before": 0, "after": 0}


def test_rows_at_or_after_t2_are_never_in_a_pack_and_the_cut_is_recorded():
    late = datetime(2022, 9, 8, 20, 0)
    rows = [
        tx(100, late, "A", "B"),
        tx(1, datetime(2022, 9, 8, 23, 59), "A", "C"),  # last minute before t2: in
        tx(2, T2, "A", "D"),  # exactly t2: out
        tx(3, datetime(2022, 9, 9, 1, 0), "A", "E"),  # after t2: out
    ]
    account = sender(pack_for(rows))
    assert ids(account["context"]["after"]) == [1]
    assert account["window"]["cut_at_t2"] is True
    assert account["window"]["transactions"] == 1
    early = sender(pack_for([alert_row(), tx(1, at(5), "A", "C")]))
    assert early["window"]["cut_at_t2"] is False


def test_ties_in_time_are_ordered_by_tx_index_and_split_around_the_alert():
    rows = [
        alert_row(),
        tx(99, ALERT_TIME, "A", "C"),  # same minute, earlier tx_index: before
        tx(101, ALERT_TIME, "A", "D"),  # same minute, later tx_index: after
        tx(10, at(-5), "A", "E"),
        tx(11, at(-5), "A", "F"),  # same time as 10: higher tx_index first on the before side
        tx(20, at(5), "A", "G"),
        tx(21, at(5), "A", "H"),  # on the after side the lower tx_index comes first
    ]
    account = sender(pack_for(rows))
    assert ids(account["context"]["before"]) == [99, 11, 10]
    assert ids(account["context"]["after"]) == [101, 20, 21]
    assert minutes(account["context"]["before"]) == [0, -5, -5]


def test_top_alerts_rank_by_score_then_tx_index_and_restart_each_day():
    scored = pl.DataFrame(
        {
            "tx_index": [5, 3, 4, 9, 8, 7],
            "timestamp": [datetime(2022, 9, 7, 1, 0)] * 3 + [datetime(2022, 9, 8, 1, 0)] * 3,
            "score": [0.5, 0.5, 0.5, 0.2, 0.9, 0.2],
        }
    )
    top = top_alerts(scored, per_day=2)
    assert top["tx_index"].to_list() == [3, 4, 8, 7]
    assert top["rank"].to_list() == [1, 2, 1, 2]
    assert [str(d) for d in top["day"]] == ["2022-09-07", "2022-09-07", "2022-09-08", "2022-09-08"]


def test_counts_use_the_receiving_currency_in_and_the_payment_currency_out():
    rows = [
        alert_row(),
        tx(1, at(-30), "C", "A", paid=10.0),
        tx(2, at(-20), "C", "A", paid=10.0),
        tx(3, at(-10), "D", "A", paid=5.0, currency="GBP", received=6.0, received_in="EUR"),
        tx(4, at(5), "A", "E", paid=7.0),
    ]
    counts = sender(pack_for(rows))["counts"]
    assert counts["distinct_counterparties_in"] == 2
    assert counts["distinct_counterparties_out"] == 1
    assert counts["total_in_by_currency"] == {"EUR": 6.0, "USD": 20.0}
    assert counts["total_out_by_currency"] == {"USD": 7.0}
    assert counts["self_transfers"] == {"count": 0, "total_by_currency": {}}


def test_self_transfers_are_context_but_not_counterparties_or_totals():
    rows = [
        alert_row(),
        tx(1, at(-5), "A", "A", paid=3.0),
        tx(2, at(6), "A", "A", paid=2.5),
        tx(3, at(7), "A", "E", paid=7.0),
    ]
    account = sender(pack_for(rows))
    before, after = account["context"]["before"], account["context"]["after"]
    # They stay in the context, flagged, with the account as both ends.
    assert [r["is_self_transfer"] for r in before] == [True]
    assert [r["account_role"] for r in before] == ["both"]
    assert [r["is_self_transfer"] for r in after] == [True, False]
    counts = account["counts"]
    # They are not counterparties and are not in the totals, and are totalled on their own.
    assert counts["distinct_counterparties_in"] == 0
    assert counts["distinct_counterparties_out"] == 1
    assert counts["total_in_by_currency"] == {}
    assert counts["total_out_by_currency"] == {"USD": 7.0}
    assert counts["self_transfers"] == {"count": 2, "total_by_currency": {"USD": 5.5}}


def test_a_row_between_the_two_accounts_is_in_both_lists_with_each_ones_role():
    rows = [alert_row(), tx(1, at(-10), "A", "B"), tx(2, at(10), "B", "A")]
    pack = pack_for(rows)
    assert ids(sender(pack)["context"]["before"]) == [1]
    assert ids(receiver(pack)["context"]["before"]) == [1]
    assert sender(pack)["context"]["before"][0]["account_role"] == "sender"
    assert receiver(pack)["context"]["before"][0]["account_role"] == "receiver"
    assert sender(pack)["context"]["after"][0]["account_role"] == "receiver"


def test_the_alert_is_not_its_own_context_and_features_keep_their_names():
    pack = pack_for([alert_row(), tx(1, at(-1), "A", "C")])
    assert 100 not in ids(sender(pack)["context"]["before"] + sender(pack)["context"]["after"])
    assert pack["alert"]["tx_index"] == 100
    assert pack["alert"]["features"]["minutes_since_last_in"] is None
    assert pack["alert"]["features"]["fan_in_1d"] == 0.0
    assert list(pack["alert"]["features"]) == [
        "fan_in_1d",
        "fan_in_7d",
        "fan_out_1d",
        "fan_out_7d",
        "minutes_since_last_in",
        "inflow_share_left_24h",
        "is_self_transfer",
    ]


def test_report_separates_lists_of_exactly_the_cap_from_lists_with_rows_left_out():
    rows = [alert_row()]
    rows += [tx(10 + i, at(-i), "A", f"C{i}") for i in range(1, 4)]  # 3 before, cap 2
    rows += [tx(20 + i, at(i), f"D{i}", "A") for i in range(1, 3)]  # exactly 2 after
    pack = pack_for(rows, cap=2)
    report = packs.summarise([pack], {"match": True}, 1.0)
    assert report["packs"] == 1
    assert report["context_lists"] == 4  # two accounts, two sides
    # Both of A's lists hold 2 rows, but only the "before" list had a row left out.
    assert report["lists_holding_exactly_cap_rows"] == 2
    assert report["lists_with_rows_left_out"] == 1
    assert report["packs_with_a_list_holding_cap_rows"] == 1
    assert report["packs_with_rows_left_out"] == 1
    assert report["rows_left_out"] == {"before": 1, "after": 0, "total": 1}
    assert report["context_rows_per_pack"] == {"min": 4, "median": 4, "max": 4}


def test_the_report_flags_a_run_above_the_memory_limit_and_refuses_no_packs(monkeypatch):
    pack = pack_for([alert_row(), tx(1, at(-5), "A", "C")])
    monkeypatch.setattr(packs, "peak_memory_mb", lambda: 1000.0)
    assert packs.summarise([pack], {}, 1.0)["run"]["above_limit"] is False
    monkeypatch.setattr(packs, "peak_memory_mb", lambda: 5000.0)
    assert packs.summarise([pack], {}, 1.0)["run"]["above_limit"] is True
    with pytest.raises(ValueError, match="no packs"):
        packs.summarise([], {}, 1.0)
