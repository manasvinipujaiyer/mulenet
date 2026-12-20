"""Pattern parsing and matching tests on made-up transactions."""

import json
from datetime import datetime

import polars as pl
import pytest

from mulenet.convert import RAW_HEADER, convert
from mulenet.guards import RefusedDatasetError
from mulenet.patterns import build_patterns, main, parse_patterns
from mulenet.split import count_per_split, find_boundaries, split_document

T2 = datetime(2022, 9, 4)


def row(day, minute, sender, receiver, amount, label=1):
    return (
        f"2022/09/0{day} 00:0{minute},{sender},{receiver},"
        f"{amount}.00,US Dollar,{amount}.00,US Dollar,ACH,{label}"
    )


A, B, C = "010,ACC_A", "020,ACC_B", "030,ACC_C"
D, E, F = "040,ACC_D", "050,ACC_E", "060,ACC_F"

# Days hold 3, 3, 2, 1 and 1 rows, so validation is day 3 and test starts on day 4.
TRANSACTIONS = [
    row(1, 0, A, B, 10),
    row(1, 1, A, C, 20),
    row(1, 2, B, C, 30),  # laundering, in no pattern
    row(2, 0, D, E, 40),  # appears twice in the data
    row(2, 0, D, E, 40),
    row(2, 2, E, F, 50),
    row(3, 0, F, A, 60),
    row(3, 1, A, B, 70),
    row(4, 0, B, D, 80),
    row(5, 0, C, D, 90),
]


def attempt(kind, rows, detail=":  made-up detail"):
    begin = f"BEGIN LAUNDERING ATTEMPT - {kind}{detail}"
    return [begin, *rows, f"END LAUNDERING ATTEMPT - {kind}", ""]


PATTERNS = [
    *attempt("FAN-OUT", TRANSACTIONS[0:2]),
    # Entirely at or after t2: must leave no trace, not even a gap in the numbering.
    *attempt("RANDOM", [TRANSACTIONS[9]], detail=""),
    *attempt(
        "CYCLE",
        [
            TRANSACTIONS[6],  # out of time order on purpose
            TRANSACTIONS[3],  # ambiguous
            TRANSACTIONS[5],
            row(2, 1, A, B, 999),  # unmatched
            row(1, 2, "20,ACC_B", C, 30),  # differs only by a leading zero
        ],
    ),
    # Crosses t2.
    *attempt("STACK", [TRANSACTIONS[8], TRANSACTIONS[7]]),
]


def write_lines(path, lines):
    path.write_text("\n".join(lines) + "\n")
    return path


def make_files(folder, transactions=TRANSACTIONS, patterns=PATTERNS):
    folder.mkdir(exist_ok=True)
    raw = write_lines(folder / "HI-Small_Trans.csv", [",".join(RAW_HEADER), *transactions])
    parquet = folder / "hi_small.parquet"
    convert(raw, parquet)
    boundaries = find_boundaries(parquet)
    counts = count_per_split(pl.scan_parquet(parquet), boundaries.t1, boundaries.t2)
    split = folder / "split_v1.json"
    split.write_text(json.dumps(split_document(boundaries, counts, {})))
    return write_lines(folder / "HI-Small_Patterns.txt", patterns), parquet, split


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.delenv("MULENET_OPEN_TEST", raising=False)
    return make_files(tmp_path)


def test_parser_reads_attempts_and_drops_rows_from_t2(files):
    parsed = parse_patterns(files[0], T2)
    attempts = (
        parsed.select("attempt_id", "pattern_type", "attempt_cut_off").unique().sort("attempt_id")
    )
    assert attempts.rows() == [(0, "FAN-OUT", False), (1, "CYCLE", False), (2, "STACK", True)]
    assert parsed.height == 8
    assert parsed["timestamp"].max() < T2
    assert parsed["from_bank"][0] == "010"


def test_a_row_exactly_at_t2_is_dropped(tmp_path):
    rows = [row(3, 9, A, B, 1), row(4, 0, A, B, 2)]
    path = write_lines(tmp_path / "p.txt", attempt("STACK", rows))
    parsed = parse_patterns(path, T2)
    assert parsed["amount_paid"].to_list() == [1.0]
    assert parsed["attempt_cut_off"].to_list() == [True]


def test_matching_report(files):
    report, _ = build_patterns(*files)
    matching = report["matching"]
    assert matching["pattern_transactions"] == 8
    assert matching["matched_exactly"] == 5
    assert matching["share_matched_exactly"] == 0.625
    assert matching["ambiguous"] == 1
    assert matching["unmatched"] == 2
    assert matching["unmatched_that_match_ignoring_bank_leading_zeros"] == 1
    assert matching["pattern_rows_sharing_a_transaction"] == 0
    assert matching["transactions_in_more_than_one_attempt"] == 0
    assert matching["matched_but_not_labelled_laundering"] == 0


def test_attempts_and_coverage(files):
    report, _ = build_patterns(*files)
    attempts = report["attempts"]
    assert set(attempts) == {"with_rows_before_t2", "by_pattern_type"}
    assert attempts["with_rows_before_t2"] == 3
    by_type = attempts["by_pattern_type"]
    assert set(by_type) == {"FAN-OUT", "CYCLE", "STACK"}
    assert by_type["FAN-OUT"]["train_only"] == 1
    assert by_type["CYCLE"]["train_and_validation"] == 1
    assert by_type["CYCLE"]["transactions"] == 5
    assert by_type["CYCLE"]["matched_exactly"] == 2
    assert by_type["STACK"]["validation_only"] == 1
    coverage = report["laundering_by_pattern_membership"]
    counts = {name: (v["laundering"], v["in_no_pattern"]) for name, v in coverage.items()}
    assert counts == {"train": (6, 3), "validation": (2, 0), "combined": (8, 3)}
    assert coverage["combined"]["in_a_pattern"] == 5


def test_membership_table(files):
    _, membership = build_patterns(*files)
    assert membership.columns == ["tx_index", "attempt_id", "pattern_type", "attempt_cut_off"]
    assert membership["tx_index"].to_list() == [0, 1, 5, 6, 7]
    assert membership["attempt_id"].to_list() == [0, 0, 1, 1, 2]
    assert membership["attempt_cut_off"].to_list() == [False, False, False, False, True]


def test_report_ignores_what_happens_from_t2(files, tmp_path):
    changed_data = TRANSACTIONS[:8] + [row(4, 0, E, F, 1, label=0), row(5, 0, F, E, 2, label=0)]
    changed_patterns = [
        *attempt("FAN-OUT", TRANSACTIONS[0:2]),
        *PATTERNS[PATTERNS.index("BEGIN LAUNDERING ATTEMPT - CYCLE:  made-up detail") : -5],
        *attempt("STACK", [TRANSACTIONS[7], row(5, 5, E, F, 3), row(4, 4, C, A, 4)]),
        *attempt("BIPARTITE", [row(4, 1, A, F, 5)]),
    ]
    other = make_files(tmp_path / "changed", changed_data, changed_patterns)
    before, before_membership = build_patterns(*files)
    after, after_membership = build_patterns(*other)
    for report in (before, after):
        del report["input"], report["run"]
    assert before == after
    assert before_membership.equals(after_membership)


def test_report_does_not_show_which_attempts_cross_t2(files, tmp_path):
    # The same attempts, except that the last one no longer continues past t2.
    uncut = [*PATTERNS[:-5], *attempt("STACK", [TRANSACTIONS[7]])]
    before, before_membership = build_patterns(*files)
    after, after_membership = build_patterns(*make_files(tmp_path / "uncut", patterns=uncut))
    for report in (before, after):
        del report["input"], report["run"]
    assert before == after
    assert before_membership["attempt_cut_off"].any()
    assert not after_membership["attempt_cut_off"].any()


def test_report_holds_no_rows_or_account_ids(files):
    report, _ = build_patterns(*files)
    assert "ACC_" not in json.dumps(report)


@pytest.mark.parametrize(
    "lines",
    [
        [row(1, 0, A, B, 1)],
        attempt("CYCLE", [])[:-2],
        [*attempt("CYCLE", [])[:-2], "END LAUNDERING ATTEMPT - STACK"],
        [*attempt("CYCLE", [])[:-2], *attempt("STACK", [])],
        attempt("CYCLE", [row(1, 0, A, B, 1, label=0)]),
        attempt("CYCLE", ["not a row,ACC_A"]),
    ],
    ids=["outside", "unterminated", "mismatch", "nested", "label", "timestamp"],
)
def test_malformed_files_are_refused_without_quoting_rows(tmp_path, lines):
    path = write_lines(tmp_path / "p.txt", lines)
    with pytest.raises(ValueError) as error:
        parse_patterns(path, T2)
    assert "ACC_" not in str(error.value)


def test_li_patterns_file_is_refused(tmp_path):
    with pytest.raises(RefusedDatasetError):
        parse_patterns(tmp_path / "LI-Small_Patterns.txt", T2)


def test_command_writes_both_outputs(files, tmp_path):
    patterns, parquet, split = files
    membership = tmp_path / "out" / "pattern_membership.parquet"
    output = tmp_path / "out" / "patterns.json"
    main(
        [
            f"--patterns={patterns}",
            f"--parquet={parquet}",
            f"--split={split}",
            f"--membership={membership}",
            f"--output={output}",
        ]
    )
    assert pl.read_parquet(membership).height == 5
    assert json.loads(output.read_text())["membership_rows"] == 5
