"""Exploration tests on ten made-up transactions."""

import json

import polars as pl
import pytest

from mulenet.convert import RAW_HEADER, convert
from mulenet.eda import build_eda
from mulenet.split import count_per_split, find_boundaries, split_document

USD, EUR, YEN = "US Dollar", "Euro", "Yen"

# day, minute, sender, receiver, amount, received currency, paid currency, format, label
TRANSACTIONS = [
    (1, 0, "010,ACC_A", "010,ACC_A", 10, USD, USD, "Reinvestment", 0),
    (1, 1, "010,ACC_A", "020,ACC_B", 20, USD, USD, "ACH", 0),
    (1, 2, "020,ACC_B", "030,ACC_A", 30, EUR, USD, "ACH", 1),
    (2, 0, "010,ACC_A", "020,ACC_B", 40, USD, USD, "Cheque", 0),
    (2, 1, "020,ACC_B", "010,ACC_A", 50, USD, USD, "ACH", 0),
    (2, 2, "010,ACC_A", "020,ACC_B", 60, USD, USD, "ACH", 0),
    # Validation starts here.
    (3, 0, "010,ACC_A", "020,ACC_B", 70, USD, USD, "ACH", 1),
    (3, 1, "030,ACC_A", "020,ACC_B", 80, EUR, EUR, "Cheque", 0),
    # Test starts here.
    (4, 0, "040,ACC_C", "050,ACC_D", 90, YEN, USD, "Bitcoin", 1),
    (5, 0, "040,ACC_C", "040,ACC_C", 100, YEN, YEN, "Wire", 1),
]


def make_parquet(folder, transactions):
    lines = [",".join(RAW_HEADER)]
    for day, minute, sender, receiver, amount, received, paid, fmt, label in transactions:
        lines.append(
            f"2022/09/0{day} 00:0{minute},{sender},{receiver},"
            f"{amount},{received},{amount},{paid},{fmt},{label}"
        )
    folder.mkdir(exist_ok=True)
    raw = folder / "HI-Small_Trans.csv"
    raw.write_text("\n".join(lines) + "\n")
    parquet = folder / "hi_small.parquet"
    convert(raw, parquet)
    return parquet


def make_split(folder, parquet):
    boundaries = find_boundaries(parquet)
    counts = count_per_split(pl.scan_parquet(parquet), boundaries.t1, boundaries.t2)
    path = folder / "split_v1.json"
    path.write_text(json.dumps(split_document(boundaries, counts, {})))
    return path


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.delenv("MULENET_OPEN_TEST", raising=False)
    parquet = make_parquet(tmp_path, TRANSACTIONS)
    return parquet, make_split(tmp_path, parquet)


def test_statistics_over_all_days(files):
    report = build_eda(*files)["all_days"]
    assert report["transactions"] == 10
    assert report["distinct_accounts"] == 5
    assert report["calendar_days_with_transactions"] == 5
    assert report["transactions_by_date"]["2022-09-01"] == 3
    assert report["counts_by_payment_format"] == {
        "ACH": 5,
        "Cheque": 2,
        "Bitcoin": 1,
        "Reinvestment": 1,
        "Wire": 1,
    }
    assert report["payment_and_receiving_currency_differ"] == {"transactions": 2, "share": 0.2}
    assert report["self_transfers"]["transactions"] == 2
    per_account = report["transactions_per_account"]
    assert (per_account["involving"]["accounts"], per_account["involving"]["max"]) == (5, 7)
    assert per_account["involving"]["mean"] == 3.6
    assert (per_account["sent"]["accounts"], per_account["sent"]["max"]) == (4, 5)
    assert (per_account["received"]["accounts"], per_account["received"]["max"]) == (5, 5)


def test_label_statistics_cover_train_and_validation_only(files):
    report = build_eda(*files, min_group=1)
    labelled = report["train_and_validation"]
    assert labelled["totals"]["train"]["laundering"] == 1
    assert labelled["totals"]["validation"]["laundering"] == 1
    assert labelled["totals"]["combined"]["transactions"] == 8
    assert set(labelled["by_payment_format"]) == {"ACH", "Cheque", "Reinvestment"}
    assert labelled["by_payment_format"]["ACH"]["laundering"] == 2
    assert labelled["by_payment_currency"][USD]["transactions"] == 7
    assert labelled["by_receiving_currency"][EUR]["transactions"] == 2
    medians = {
        row["label"]: row["quantiles"]["p50"]
        for row in labelled["amount_paid"]["all_currencies"]
    }
    assert medians == {"laundering": 50.0, "normal": 45.0}
    assert report["full_data_laundering"]["laundering"] == 4
    assert report["full_data_laundering"]["one_in"] == 2.5
    # The only full-data laundering count is the one copied from the split file.
    mismatch = report["paper_comparison"]["paper_internal_mismatch"]
    assert set(mismatch) == {"note", "rate_implied_by_rounded_paper_counts_one_per"}


def test_small_groups_have_no_quantiles(files):
    amounts = build_eda(*files)["train_and_validation"]["amount_paid"]
    assert all(row["quantiles"] is None for row in amounts["all_currencies"])
    assert all(row["quantiles"] is None for row in amounts["by_payment_currency"])


def test_test_period_labels_do_not_change_the_report(files, tmp_path):
    parquet, split = files
    changed = TRANSACTIONS[:8] + [(*row[:-1], 0) for row in TRANSACTIONS[8:]]
    other = make_parquet(tmp_path / "changed", changed)
    before = build_eda(parquet, split, min_group=1)
    after = build_eda(other, split, min_group=1)
    del before["run"], after["run"]
    assert before == after


def test_report_holds_no_account_or_bank_keys(files):
    text = json.dumps(build_eda(*files, min_group=1))
    assert "ACC_" not in text


def test_counts_that_differ_from_the_split_file_are_refused(files):
    parquet, split = files
    document = json.loads(split.read_text())
    document["splits"]["train"]["laundering"] += 1
    split.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="train counts differ"):
        build_eda(parquet, split)
