"""Loader tests on small hand-written CSV files."""

from datetime import datetime

import polars as pl
import pytest

from mulenet.convert import RAW_HEADER, convert, scan_raw
from mulenet.guards import RefusedDatasetError, refuse_li
from mulenet.runtime import maxrss_to_mb, peak_memory_mb

HEADER = ",".join(RAW_HEADER)

# Made-up rows, out of time order. Amount Paid (1.00 to 4.00) marks the CSV order.
ROWS = [
    "2022/09/01 00:20,010,AAA111,010,AAA111,1.00,US Dollar,1.00,US Dollar,Reinvestment,0",
    "2022/09/01 00:20,03208,AAA111,001,BBB222,2.00,Euro,2.00,US Dollar,Cheque,1",
    "2022/09/01 00:00,001,BBB222,010,AAA111,3.00,US Dollar,3.00,US Dollar,Wire,0",
    "2022/09/01 00:20,001,CCC333,010,AAA111,4.00,US Dollar,4.00,US Dollar,ACH,0",
]


def write_csv(path, rows, header=HEADER):
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def raw_csv(tmp_path):
    return write_csv(tmp_path / "HI-Small_Trans.csv", ROWS)


@pytest.fixture
def converted(raw_csv, tmp_path):
    output = tmp_path / "interim" / "hi_small.parquet"
    report = convert(raw_csv, output)
    return pl.read_parquet(output), report


def test_dtypes(converted):
    frame, _ = converted
    schema = frame.schema
    assert schema["tx_index"] == pl.UInt32
    assert schema["csv_row"] == pl.UInt32
    assert schema["timestamp"] == pl.Datetime("us")
    for column in ("from_bank", "from_account", "from_account_key", "to_account_key"):
        assert schema[column] == pl.String
    for column in ("amount_received", "amount_paid"):
        assert schema[column] == pl.Float64
    for column in ("receiving_currency", "payment_currency", "payment_format"):
        assert schema[column] == pl.Categorical
    assert schema["is_laundering"] == pl.Boolean


def test_values_and_leading_zeros(converted):
    frame, _ = converted
    first = frame.row(0, named=True)
    assert first["timestamp"] == datetime(2022, 9, 1, 0, 0)
    assert first["from_bank"] == "001"
    assert frame.sort("csv_row")["is_laundering"].to_list() == [False, True, False, False]


def test_same_account_id_at_two_banks_gives_two_keys(converted):
    frame, report = converted
    keys = frame.filter(pl.col("from_account") == "AAA111")["from_account_key"].to_list()
    assert sorted(keys) == ["010:AAA111", "03208:AAA111"]
    assert report["accounts"]["distinct_account_ids"] == 3
    assert report["accounts"]["distinct_bank_account_pairs"] == 4
    assert report["accounts"]["account_ids_at_more_than_one_bank"] == 1
    assert report["accounts"]["max_banks_for_one_account_id"] == 2


def test_timestamp_order_keeps_csv_order_for_ties(converted):
    frame, report = converted
    assert frame["tx_index"].to_list() == [0, 1, 2, 3]
    assert frame["amount_paid"].to_list() == [3.0, 1.0, 2.0, 4.0]
    assert frame["csv_row"].to_list() == [2, 0, 1, 3]
    assert report["rows"] == 4


def test_tie_order_holds_on_a_larger_file(tmp_path):
    count = 200_000
    rows = [
        f"2022/09/01 00:0{2 - i % 3},010,AAA111,010,BBB222,{i},US Dollar,{i},US Dollar,ACH,0"
        for i in range(count)
    ]
    output = tmp_path / "hi_small.parquet"
    convert(write_csv(tmp_path / "HI-Small_Trans.csv", rows), output)
    got = pl.read_parquet(output, columns=["amount_paid"])["amount_paid"].to_list()
    expected = [float(i) for start in (2, 1, 0) for i in range(start, count, 3)]
    assert got == expected


@pytest.mark.parametrize(
    "bad_row",
    [
        ROWS[0][:-1] + "2",
        ROWS[0].replace("2022/09/01 00:20", "01-09-2022 00:20"),
        ROWS[0].replace("1.00,US Dollar", "abc,US Dollar", 1),
        ROWS[0].replace(",Reinvestment,", ",,"),
    ],
    ids=["label", "timestamp", "amount", "missing"],
)
def test_bad_values_fail_and_leave_no_output(tmp_path, bad_row):
    source = write_csv(tmp_path / "HI-Small_Trans.csv", [ROWS[1], bad_row])
    output = tmp_path / "hi_small.parquet"
    with pytest.raises((ValueError, pl.exceptions.PolarsError)):
        convert(source, output)
    assert list(tmp_path.glob("hi_small*")) == []


def test_unexpected_header_is_refused(tmp_path):
    source = write_csv(tmp_path / "HI-Small_Trans.csv", ROWS, header=HEADER.replace("To", "Into"))
    with pytest.raises(ValueError, match="Unexpected CSV header"):
        scan_raw(source)


@pytest.mark.parametrize("name", ["LI-Small_Trans.csv", "li-small_trans.csv", "li_small.parquet"])
def test_li_file_names_are_refused(tmp_path, name):
    with pytest.raises(RefusedDatasetError):
        refuse_li(tmp_path / name)


def test_loader_refuses_li_input_and_output(tmp_path, raw_csv):
    li_csv = write_csv(tmp_path / "LI-Small_Trans.csv", ROWS)
    with pytest.raises(RefusedDatasetError):
        scan_raw(li_csv)
    with pytest.raises(RefusedDatasetError):
        convert(li_csv, tmp_path / "hi_small.parquet")
    with pytest.raises(RefusedDatasetError):
        convert(raw_csv, tmp_path / "li_small.parquet")


def test_link_to_an_li_file_is_refused(tmp_path):
    li_csv = write_csv(tmp_path / "LI-Small_Trans.csv", ROWS)
    link = tmp_path / "HI-Small_Trans.csv"
    link.symlink_to(li_csv)
    with pytest.raises(RefusedDatasetError):
        scan_raw(link)


def test_peak_memory_units():
    assert maxrss_to_mb(1024 * 1024, "darwin") == 1.0
    assert maxrss_to_mb(1024, "linux") == 1.0
    assert peak_memory_mb() > 0
