"""Feature tests on hand-built mini graphs and made-up random tables."""

import json
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from mulenet.data import scan_history
from mulenet.features import (
    FEATURE_COLUMNS,
    INPUT_COLUMNS,
    build_features,
    compute_features,
    main,
    misaligned_rows,
)
from mulenet.guards import RefusedDatasetError, TestSplitLockedError

START = datetime(2022, 9, 1)
H = 60  # minutes
D = 24 * H
USD, EUR, YEN = "US Dollar", "Euro", "Yen"


def tx(minute, sender, receiver, paid=10.0, currency=USD, received=None, received_currency=None):
    """One transaction. The amount received matches the payment unless given."""
    return {
        "timestamp": START + timedelta(minutes=minute),
        "from_account_key": sender,
        "to_account_key": receiver,
        "amount_received": float(paid if received is None else received),
        "receiving_currency": received_currency or currency,
        "amount_paid": float(paid),
        "payment_currency": currency,
    }


def table(rows):
    return pl.DataFrame([{"tx_index": i, **row} for i, row in enumerate(rows)])


def features_of(rows):
    return compute_features(table(rows))


def column(rows, name):
    return features_of(rows)[name].to_list()


def test_single_transaction_has_no_history():
    row = features_of([tx(0, "A", "B", paid=42)]).row(0, named=True)
    assert row == {
        "tx_index": 0,
        "fan_in_1d": 0,
        "fan_in_7d": 0,
        "fan_out_1d": 0,
        "fan_out_7d": 0,
        "minutes_since_last_in": None,
        "inflow_share_left_24h": None,
        "is_round_100": 0,
        "is_round_1000": 0,
        "is_self_transfer": 0,
    }


def test_output_columns_are_numbers_and_hold_no_ids():
    result = features_of([tx(0, "A", "B"), tx(1, "B", "C")])
    assert result.columns == ["tx_index", *FEATURE_COLUMNS]
    assert all(dtype.is_numeric() for dtype in result.dtypes)


def test_fan_in_counts_distinct_senders_in_each_window():
    rows = [
        tx(0, "A", "R"),  # nothing before: 1d 0, 7d 0
        tx(H, "B", "R"),  # A: 1 and 1
        tx(2 * H, "A", "R"),  # A (row 0, though also this row's sender) and B: 2 and 2
        tx(D, "C", "R"),  # row 0 is exactly 24 h old and still counts: A, B: 2 and 2
        tx(D + 1, "E", "R"),  # row 0 has left 1d: B, A, C: 3. 7d: A, B, C: 3
        tx(7 * D, "F", "R"),  # 1d: none: 0. 7d reaches row 0: A, B, C, E: 4
        # 1d: F: 1. 7d starts at H+1, so rows 0 and 1 (B) are out: A, C, E, F: 4
        tx(7 * D + H + 1, "G", "R"),
    ]
    assert column(rows, "fan_in_1d") == [0, 1, 2, 2, 3, 0, 1]
    assert column(rows, "fan_in_7d") == [0, 1, 2, 2, 3, 4, 4]


def test_fan_out_counts_distinct_receivers():
    rows = [
        tx(0, "S", "X"),  # nothing before: 0
        tx(H, "S", "Y"),  # X: 1
        tx(2 * H, "S", "X"),  # X (row 0) and Y: 2
        tx(3 * H, "X", "S"),  # X has paid nobody before: 0. Money into S is not fan-out
        tx(D + 2 * H + 1, "S", "Z"),  # 1d: row 2 is just too old: 0. 7d: X, Y: 2
    ]
    assert column(rows, "fan_out_1d") == [0, 1, 2, 0, 0]
    assert column(rows, "fan_out_7d") == [0, 1, 2, 0, 2]
    # Only row 2 has another sender-to-same-receiver row before it (row 0).
    assert column(rows, "fan_in_1d") == [0, 0, 1, 0, 0]


def test_same_timestamp_rows_see_each_other_but_not_themselves():
    three = [tx(0, "A", "R"), tx(0, "B", "R"), tx(0, "C", "R")]
    assert column(three, "fan_in_1d") == [2, 2, 2]  # the other two, even if listed later
    repeated = [tx(0, "A", "R"), tx(0, "A", "R")]
    assert column(repeated, "fan_in_1d") == [1, 1]  # each sees A through the other
    split_payment = [tx(0, "S", "X"), tx(0, "S", "Y")]
    assert column(split_payment, "fan_out_1d") == [1, 1]


def test_same_timestamp_money_counts_whatever_the_listing_order():
    rows = [
        tx(0, "S", "Z", paid=30),  # other payment 20 of inflow 100: 0.2
        tx(0, "S", "Z", paid=20),  # other payment 30 of inflow 100: 0.3
        tx(0, "X", "S", paid=100),  # X received nothing
    ]
    assert column(rows, "minutes_since_last_in") == [0.0, 0.0, None]
    assert column(rows, "inflow_share_left_24h") == [0.2, 0.3, None]


def test_self_transfers_are_flagged_and_are_not_history():
    rows = [
        tx(0, "A", "A", paid=500),  # no history
        tx(H, "A", "B"),  # row 0 is neither a counterparty nor an inflow
        tx(2 * H, "B", "A", paid=100),  # B got row 1 an hour ago and has repaid nothing else
        tx(3 * H, "A", "A", paid=999),  # in: B. out: B. inflow 100 an hour ago, none paid
        tx(4 * H, "A", "C", paid=40),  # row 3 is not an outflow: share 0
        tx(5 * H, "A", "D", paid=5),  # paid since the inflow: row 4's 40 of 100
    ]
    result = features_of(rows)
    assert result["is_self_transfer"].to_list() == [1, 0, 0, 1, 0, 0]
    assert result["fan_out_1d"].to_list() == [0, 0, 0, 1, 1, 2]
    assert result["fan_in_1d"].to_list() == [0, 0, 0, 1, 0, 0]
    assert result["minutes_since_last_in"].to_list() == [None, None, 60, 60, 120, 180]
    assert result["inflow_share_left_24h"].to_list() == [None, None, 0.0, 0.0, 0.0, 0.4]


def test_flow_speed_and_the_24_hour_window():
    rows = [
        tx(0, "S", "Y", paid=50),  # S has received nothing: both missing
        tx(H, "X", "S", paid=100),  # X has received nothing
        tx(2 * H, "S", "Z", paid=30),  # row 0 was before the money arrived: 0 of 100
        tx(3 * H, "S", "Z", paid=20),  # 30 of 100
        tx(4 * H, "S", "Z", paid=200),  # 30 + 20 of 100
        tx(5 * H, "S", "Z", paid=1),  # 250 of 100, capped at 1
        tx(25 * H, "X", "S", paid=100),
        # Row 1 is exactly 24 h old: inflow 200, paid since then 251, capped at 1.
        tx(25 * H, "S", "Z", paid=10),
        # Row 1 has left: inflow 100 from minute 25 h, paid since then 10.
        tx(25 * H + 1, "S", "Z", paid=5),
        # No inflow in 24 h, but the last one is still 25 h = 1500 minutes back.
        tx(50 * H, "S", "Z", paid=5),
    ]
    assert column(rows, "minutes_since_last_in") == [
        None, None, 60, 120, 180, 240, None, 0, 1, 1500
    ]  # fmt: skip
    assert column(rows, "inflow_share_left_24h") == [
        None, None, 0.0, 0.3, 0.5, 1.0, None, 1.0, 0.1, None
    ]  # fmt: skip


def test_share_uses_the_payment_currency_only():
    rows = [
        tx(0, "X", "S", paid=100, currency=USD),
        # X pays dollars and S receives 900 euros.
        tx(H, "X", "S", paid=1000, currency=USD, received=900, received_currency=EUR),
        tx(2 * H, "S", "Z", paid=45, currency=EUR),  # 0 of 900 euros
        tx(3 * H, "S", "Z", paid=90, currency=USD),  # 0 of 100 dollars; euros ignored
        tx(4 * H, "S", "Z", paid=9, currency=EUR),  # 45 of 900
        tx(5 * H, "S", "Z", paid=1, currency=USD),  # 90 of 100
        tx(6 * H, "S", "Z", paid=5, currency=YEN),  # no yen received
    ]
    assert column(rows, "inflow_share_left_24h") == [None, None, 0.0, 0.0, 0.05, 0.9, None]
    # Time since the last inflow is not limited to one currency.
    assert column(rows, "minutes_since_last_in")[-1] == 300


def test_round_amount_flags_use_the_payment_amount():
    amounts = [100, 1000, 150, 0, 100.000001, 2_000_000, 50]
    rows = [tx(i, "A", "B", paid=amount) for i, amount in enumerate(amounts)]
    rows.append(tx(9, "A", "B", paid=300, received=150))
    assert column(rows, "is_round_100") == [1, 1, 0, 0, 0, 1, 0, 1]
    assert column(rows, "is_round_1000") == [0, 1, 0, 0, 0, 1, 0, 0]


def random_rows(seed, count=300):
    """Few accounts and a coarse clock, to force ties, window edges and self-transfers."""
    rng = np.random.default_rng(seed)
    accounts = ["A", "B", "C", "D", "E", "F"]
    currencies = [USD, EUR, YEN]
    return [
        tx(
            int(rng.integers(0, 48)) * 6 * H,
            str(rng.choice(accounts)),
            str(rng.choice(accounts)),
            paid=int(rng.integers(1, 500)),
            currency=str(rng.choice(currencies)),
            received=int(rng.integers(1, 500)),
            received_currency=str(rng.choice(currencies)),
        )
        for _ in range(count)
    ]


def brute_force(rows, strict=False):
    """The definitions in docs/features.md, applied row by row with no shortcuts.

    With ``strict`` only transactions strictly before the row's time are history.
    """
    expected = []
    day = timedelta(days=1)
    for i, row in enumerate(rows):
        now, sender, receiver = row["timestamp"], row["from_account_key"], row["to_account_key"]
        history = [
            other
            for j, other in enumerate(rows)
            if j != i
            and other["from_account_key"] != other["to_account_key"]
            and (other["timestamp"] < now if strict else other["timestamp"] <= now)
        ]
        values = {"tx_index": i}
        for suffix, window in (("1d", day), ("7d", 7 * day)):
            recent = [o for o in history if o["timestamp"] >= now - window]
            values[f"fan_in_{suffix}"] = len(
                {o["from_account_key"] for o in recent if o["to_account_key"] == receiver}
            )
            values[f"fan_out_{suffix}"] = len(
                {o["to_account_key"] for o in recent if o["from_account_key"] == sender}
            )
        incoming = [o for o in history if o["to_account_key"] == sender]
        values["minutes_since_last_in"] = (
            (now - max(o["timestamp"] for o in incoming)).total_seconds() / 60
            if incoming
            else None
        )
        currency = row["payment_currency"]
        inflows = [
            o
            for o in incoming
            if o["receiving_currency"] == currency and o["timestamp"] >= now - day
        ]
        share = None
        if inflows:
            first = min(o["timestamp"] for o in inflows)
            paid = sum(
                o["amount_paid"]
                for o in history
                if o["from_account_key"] == sender
                and o["payment_currency"] == currency
                and o["timestamp"] >= first
            )
            share = min(1.0, paid / sum(o["amount_received"] for o in inflows))
        values["inflow_share_left_24h"] = share
        for unit in (100, 1000):
            values[f"is_round_{unit}"] = int(
                row["amount_paid"] > 0 and row["amount_paid"] % unit == 0
            )
        values["is_self_transfer"] = int(sender == receiver)
        expected.append(values)
    return expected


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_matches_brute_force(seed):
    rows = random_rows(seed)
    for got, expected in zip(
        features_of(rows).iter_rows(named=True), brute_force(rows), strict=True
    ):
        assert got == pytest.approx(expected)


def test_chunk_size_does_not_change_the_result(monkeypatch):
    rows = random_rows(4)
    whole = features_of(rows)
    monkeypatch.setattr("mulenet.features.CHUNK_ROWS", 7)
    assert_frame_equal(features_of(rows), whole)


def test_row_order_of_the_input_does_not_matter():
    data = table(random_rows(5))
    shuffled = data.sample(fraction=1, shuffle=True, seed=1)
    assert_frame_equal(compute_features(shuffled), compute_features(data))


def test_a_later_transaction_changes_no_earlier_row():
    rows = random_rows(6)
    before = features_of(rows)
    last = 47 * 6 * H
    later = [
        tx(last + 1, "A", "B", paid=100),
        tx(last + 1, "B", "A", paid=100),
        tx(last + 2, "C", "C"),
    ]
    for extra in later:
        after = features_of([*rows, extra])
        assert_frame_equal(after.head(len(rows)), before)


def test_no_row_depends_on_anything_after_its_own_time():
    data = table(random_rows(7))
    full = compute_features(data)
    for day in (1, 4, 9):
        seen = data.filter(pl.col("timestamp") <= START + timedelta(days=day))
        expected = full.join(seen.select("tx_index"), on="tx_index", how="semi")
        assert_frame_equal(compute_features(seen), expected.sort("tx_index"))


def test_timestamp_unit_does_not_change_the_windows():
    data = table(random_rows(9))
    nanoseconds = data.with_columns(pl.col("timestamp").cast(pl.Datetime("ns")))
    assert_frame_equal(compute_features(nanoseconds), compute_features(data))


def test_labels_are_not_needed_and_make_no_difference():
    data = table(random_rows(8))
    labelled = data.with_columns(is_laundering=pl.col("tx_index") % 2 == 0)
    assert "is_laundering" not in INPUT_COLUMNS
    assert_frame_equal(compute_features(labelled), compute_features(data))


def strict_features_of(rows):
    return compute_features(table(rows), strict_minute=True)


def strict_column(rows, name):
    return strict_features_of(rows)[name].to_list()


def test_strict_minute_same_minute_rows_change_fan_counts():
    fan_in = [tx(0, "A", "R"), tx(0, "B", "R"), tx(H, "C", "R")]
    assert column(fan_in, "fan_in_1d") == [1, 1, 2]
    assert strict_column(fan_in, "fan_in_1d") == [0, 0, 2]
    fan_out = [tx(0, "S", "X"), tx(0, "S", "Y"), tx(H, "S", "Z")]
    assert column(fan_out, "fan_out_1d") == [1, 1, 2]
    assert strict_column(fan_out, "fan_out_1d") == [0, 0, 2]
    assert strict_column(fan_out, "fan_out_7d") == [0, 0, 2]


def test_strict_minute_same_minute_inflow_is_not_the_last_inflow():
    rows = [tx(0, "X", "S"), tx(0, "S", "Z"), tx(H, "S", "Z")]
    assert column(rows, "minutes_since_last_in") == [None, 0.0, 60.0]
    assert strict_column(rows, "minutes_since_last_in") == [None, None, 60.0]


def test_strict_minute_same_minute_payments_do_not_count_in_the_share():
    rows = [
        tx(0, "X", "S", paid=100),
        tx(H, "S", "Z", paid=40),  # primary sees the other payment of 20 at the same minute
        tx(H, "S", "Z", paid=20),  # primary sees the other payment of 40 at the same minute
    ]
    assert column(rows, "inflow_share_left_24h") == [None, 0.2, 0.4]
    assert strict_column(rows, "inflow_share_left_24h") == [None, 0.0, 0.0]
    same_minute_inflow = [tx(0, "X", "S", paid=100), tx(0, "S", "Z", paid=30)]
    assert column(same_minute_inflow, "inflow_share_left_24h") == [None, 0.0]
    assert strict_column(same_minute_inflow, "inflow_share_left_24h") == [None, None]


def test_strict_minute_keeps_self_transfers_out_of_history_and_flags_them():
    rows = [tx(0, "A", "B"), tx(H, "A", "A", paid=500), tx(2 * H, "A", "C")]
    result = strict_features_of(rows)
    assert result["is_self_transfer"].to_list() == [0, 1, 0]
    assert result["fan_out_1d"].to_list() == [0, 1, 1]


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_strict_minute_matches_brute_force(seed):
    rows = random_rows(seed)
    for got, expected in zip(
        strict_features_of(rows).iter_rows(named=True), brute_force(rows, strict=True), strict=True
    ):
        assert got == pytest.approx(expected)


def test_strict_minute_differs_from_primary_when_minutes_tie():
    rows = random_rows(2)
    assert not features_of(rows).equals(strict_features_of(rows))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_strict_minute_rows_never_see_their_own_minute(seed):
    rows = random_rows(seed)
    base = strict_features_of(rows)
    when = rows[10]["timestamp"]
    minute = int((when - START).total_seconds() // 60)
    extra = [tx(minute, "A", "B", paid=77), tx(minute, "B", "A", paid=55), tx(minute, "C", "C")]
    after = strict_features_of([*rows, *extra])
    seen = [i for i, row in enumerate(rows) if row["timestamp"] <= when]
    assert_frame_equal(
        after.filter(pl.col("tx_index").is_in(seen)), base.filter(pl.col("tx_index").is_in(seen))
    )


def test_strict_minute_a_later_transaction_changes_no_earlier_row():
    rows = random_rows(6)
    before = strict_features_of(rows)
    last = 47 * 6 * H
    later = [
        tx(last + 1, "A", "B", paid=100),
        tx(last + 1, "B", "A", paid=100),
        tx(last + 2, "C", "C"),
    ]
    for extra in later:
        assert_frame_equal(strict_features_of([*rows, extra]).head(len(rows)), before)


def test_strict_minute_no_row_depends_on_anything_after_its_own_time():
    data = table(random_rows(7))
    full = compute_features(data, strict_minute=True)
    for day in (1, 4, 9):
        seen = data.filter(pl.col("timestamp") <= START + timedelta(days=day))
        expected = full.join(seen.select("tx_index"), on="tx_index", how="semi")
        assert_frame_equal(compute_features(seen, strict_minute=True), expected.sort("tx_index"))


def test_strict_minute_labels_are_not_needed_and_make_no_difference():
    data = table(random_rows(8))
    labelled = data.with_columns(is_laundering=pl.col("tx_index") % 2 == 0)
    assert_frame_equal(
        compute_features(labelled, strict_minute=True), compute_features(data, strict_minute=True)
    )


def test_strict_minute_refuses_timestamps_that_are_not_whole_minutes():
    data = table(random_rows(1)).with_columns(pl.col("timestamp") + pl.duration(seconds=30))
    assert misaligned_rows(data["timestamp"]) == data.height
    with pytest.raises(ValueError, match="whole minutes"):
        compute_features(data, strict_minute=True)
    compute_features(data)  # the primary rule has no such requirement


def test_strict_minute_mode_is_recorded_in_the_report(tmp_path):
    parquet, split = write_inputs(tmp_path)
    report, frames = build_features(parquet, split, strict_minute=True)
    assert "strict-minute" in report["time_rule"]
    assert frames["validation"]["tx_index"].to_list() == [2]
    primary_report, _ = build_features(parquet, split)
    assert "time_rule" not in primary_report


# Two train rows (days 1-2), one validation row (day 3), then test rows.
SPLIT_ROWS = [
    tx(0, "A", "B"),
    tx(D, "B", "C"),
    tx(2 * D, "C", "A"),
    tx(3 * D, "A", "B"),
    tx(4 * D, "B", "C"),
]


def write_inputs(folder, rows=SPLIT_ROWS):
    folder.mkdir(exist_ok=True)
    parquet = folder / "hi_small.parquet"
    table(rows).with_columns(is_laundering=pl.lit(False)).write_parquet(parquet)
    split = folder / "split_v1.json"
    split.write_text(
        json.dumps(
            {
                "t1": (START + timedelta(days=2)).isoformat(),
                "t2": (START + timedelta(days=3)).isoformat(),
                "splits": {"train": {"rows": 2}, "validation": {"rows": 1}},
            }
        )
    )
    return parquet, split


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.delenv("MULENET_OPEN_TEST", raising=False)
    return write_inputs(tmp_path)


def test_history_loader_has_no_labels_and_stops_at_the_split_end(inputs):
    train = scan_history("train", *inputs).collect().sort("tx_index")
    validation = scan_history("validation", *inputs).collect().sort("tx_index")
    assert "is_laundering" not in validation.columns
    assert train["tx_index"].to_list() == [0, 1]
    assert validation["tx_index"].to_list() == [0, 1, 2]


def test_history_loader_refuses_test_and_reserved_files(inputs, tmp_path):
    with pytest.raises(TestSplitLockedError):
        scan_history("test", *inputs)
    with pytest.raises(RefusedDatasetError):
        scan_history("train", tmp_path / "li_x.parquet", inputs[1])


def test_only_rows_before_t2_are_featured(inputs):
    report, frames = build_features(*inputs)
    assert frames["train"]["tx_index"].to_list() == [0, 1]
    assert frames["validation"]["tx_index"].to_list() == [2]
    assert report["rows"] == {"train": 2, "validation": 1, "total": 3}
    missing = report["features"]["all"]["minutes_since_last_in"]["missing"]
    assert missing == 1  # only the first sender had received nothing
    assert report["features"]["validation"]["minutes_since_last_in"]["max"] == D
    assert set(report["features"]["train"]) == set(FEATURE_COLUMNS)


def test_rows_from_t2_change_nothing(inputs, tmp_path):
    changed = [*SPLIT_ROWS[:3], tx(3 * D, "C", "C", paid=1000)]
    before_report, before = build_features(*inputs)
    after_report, after = build_features(*write_inputs(tmp_path / "changed", changed))
    del before_report["run"], after_report["run"]
    assert before_report == after_report
    for name in before:
        assert_frame_equal(before[name], after[name])


def test_row_counts_that_differ_from_the_split_file_are_refused(inputs):
    parquet, split = inputs
    document = json.loads(split.read_text())
    document["splits"]["train"]["rows"] = 3
    split.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="train row count"):
        build_features(parquet, split)


def test_command_refuses_a_reserved_output_before_reading(tmp_path):
    # The input does not exist, so reading first would fail with a different error.
    with pytest.raises(RefusedDatasetError):
        main([f"--parquet={tmp_path / 'missing.parquet'}", f"--output-dir={tmp_path / 'li_x'}"])


def test_command_writes_features_and_report(inputs, tmp_path):
    parquet, split = inputs
    output = tmp_path / "features"
    report = tmp_path / "report.json"
    main(
        [
            f"--parquet={parquet}",
            f"--split={split}",
            f"--output-dir={output}",
            f"--report={report}",
        ]
    )
    written = sorted(path.name for path in output.iterdir())
    assert written == ["train.parquet", "validation.parquet"]
    assert pl.read_parquet(output / "train.parquet").columns == ["tx_index", *FEATURE_COLUMNS]
    assert json.loads(report.read_text())["rows"]["total"] == 3
