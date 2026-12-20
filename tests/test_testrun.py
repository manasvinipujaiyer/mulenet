"""The test-run code on made-up data. MULENET_OPEN_TEST is never set."""

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from test_patterns import attempt, make_files, write_lines

from mulenet import data, patterns, testrun
from mulenet.guards import TestSplitLockedError


def made_up(day: int, index: int, sender: int, receiver: int, label: int) -> str:
    return (
        f"2022/09/0{day} {index // 60:02d}:{index % 60:02d},010,S{sender},010,S{receiver},"
        f"{index + 1}.00,US Dollar,{index + 1}.00,US Dollar,ACH,{label}"
    )


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.delenv("MULENET_OPEN_TEST", raising=False)
    rng = np.random.default_rng(0)
    transactions = []
    # Six days, so the 60/20/20 rule leaves several training days.
    for day in range(1, 7):
        for index in range(200):
            sender, receiver = (int(v) for v in rng.integers(0, 15, 2))
            label = int(index % 17 == 0)
            transactions.append(made_up(day, index, sender, receiver, label))
    laundering = [line for line in transactions if line.endswith(",1")]
    lines = [
        *attempt("CYCLE", [laundering[-30], laundering[-1]]),
        *attempt("STACK", [laundering[15], laundering[30]]),
    ]
    _, parquet, split = make_files(tmp_path, transactions, lines)
    return write_lines(tmp_path / "HI-Small_Patterns.txt", lines), parquet, split, tmp_path


def evaluate(files, split, names):
    pattern_path, parquet, split_path, folder = files
    return testrun.evaluate(
        split, names, parquet, split_path, pattern_path, folder / "models", resamples=20
    )


def test_test_period_is_refused_while_locked(files):
    with pytest.raises(TestSplitLockedError):
        evaluate(files, "test", ("headline",))
    _, t2 = data.read_boundaries(files[2])
    with pytest.raises(TestSplitLockedError):
        patterns.parse_patterns(files[0], t2, include_test=True)


def test_pattern_read_keeps_later_rows_only_when_open(files, monkeypatch):
    _, t2 = data.read_boundaries(files[2])
    closed = patterns.parse_patterns(files[0], t2)
    assert closed["timestamp"].max() < t2
    # The guard is replaced, so the variable itself is never set.
    monkeypatch.setattr(patterns, "check_split", lambda split: split)
    opened = patterns.parse_patterns(files[0], t2, include_test=True)
    assert opened.height == 4 > closed.height
    # Closed, an attempt reaching t2 is cut off. Open, none is: nothing is cut at t2.
    assert closed["attempt_cut_off"].any()
    assert opened["attempt_cut_off"].to_list() == [False] * opened.height


def test_dry_run_covers_every_measure(files):
    result = evaluate(files, "validation", ("second",))
    model = result["models"]["second"]
    assert set(model) >= {
        "classification",
        "seed_f1",
        "bootstrap_f1_ci95",
        "alerts",
        "mule_ranking",
        "time_to_detection",
        "pattern_recall",
        "model_files",
    }
    assert len(model["seed_f1"]["values"]) == 5
    assert model["classification"]["f1"] == model["seed_f1"]["values"][0]
    assert set(model["time_to_detection"]) == {"primary", "strict_minute"}
    # The dry run never says how many attempts cross the period's edges.
    assert "crossing" not in json.dumps(model["time_to_detection"])
    assert model["training_rows"]["from"].startswith("2022-09-02")


def test_headline_cannot_be_scored_on_its_own_training_rows(files):
    with pytest.raises(ValueError, match="overlap"):
        evaluate(files, "validation", ("headline",))


def test_the_full_path_runs_on_made_up_data(files, monkeypatch, capsys):
    for module in (testrun, data, patterns):
        monkeypatch.setattr(module, "check_split", lambda split: split)
    result = evaluate(files, "test", ("headline", "second"))
    assert set(result["models"]) == {"headline", "second"}
    assert result["patterns"]["rows_matching_no_transaction"] == 0
    assert capsys.readouterr().out == ""
    # The test-mode shape serialises, with the crossing split the dry run hides.
    shape = json.loads(json.dumps(result))["models"]["headline"]["time_to_detection"]
    assert {"with_crossing", "without_crossing", "crossing_attempts"} <= set(shape["primary"])


def test_write_once_never_overwrites(tmp_path):
    path = tmp_path / "result.json"
    testrun.write_once(path, {"a": 1})
    with pytest.raises(FileExistsError):
        testrun.write_once(path, {"a": 2})
    assert json.loads(path.read_text()) == {"a": 1}
    assert list(tmp_path.iterdir()) == [path]


def test_a_failure_prints_no_message_and_writes_nothing(tmp_path, monkeypatch, capsys):
    def explode(*args, **kwargs):
        raise ValueError("secret count 1611")

    monkeypatch.setattr(testrun, "evaluate", explode)
    output = tmp_path / "result.json"
    with pytest.raises(SystemExit):
        testrun.quietly(lambda: testrun.run(output, {}, "test", ("headline",), testrun.write_once))
    captured = capsys.readouterr()
    assert "ValueError" in captured.err
    assert "1611" not in captured.err + captured.out
    assert not list(tmp_path.iterdir())


def test_preconditions(tmp_path, monkeypatch):
    monkeypatch.delenv("MULENET_OPEN_TEST", raising=False)
    output = tmp_path / "result.json"
    with pytest.raises(TestSplitLockedError):
        testrun.check_preconditions(output, None, None)
    monkeypatch.setattr(testrun, "check_split", lambda split: split)
    monkeypatch.setattr(testrun, "git", lambda *args: " M file.py")
    with pytest.raises(testrun.Refused, match="not clean"):
        testrun.check_preconditions(output, None, None)


def test_unregistered_pattern_type_is_refused(files):
    pattern_path = files[0]
    pattern_path.write_text(pattern_path.read_text().replace("STACK", "SPIRAL"))
    with pytest.raises(ValueError, match="not pre-registered"):
        evaluate(files, "validation", ("second",))


def test_code_commit_and_corrected_run_preconditions(tmp_path, monkeypatch):
    changed = {"files": ""}

    def fake_git(*args):
        return changed["files"] if args[0] == "diff" else ""

    document = tmp_path / "preregistration.md"
    monkeypatch.setattr(testrun, "check_split", lambda split: split)
    monkeypatch.setattr(testrun, "git", fake_git)
    monkeypatch.setattr(testrun, "PREREGISTRATION", str(document))
    # The real models/ folder holds the test run's attempt-1, so use an empty one.
    monkeypatch.setattr(testrun, "MODELS_DIR", str(tmp_path / "models"))
    output = tmp_path / "result.json"

    document.write_text("**Code commit:** to be filled with the merge commit of step 2\n")
    with pytest.raises(testrun.Refused, match="name the code commit"):
        testrun.check_preconditions(output, None, None)
    document.write_text("**Code commit:** `0123abc`\n")
    changed["files"] = "src/mulenet/model.py"
    with pytest.raises(testrun.Refused, match="differs"):
        testrun.check_preconditions(output, None, None)
    changed["files"] = ""
    with pytest.raises(testrun.Refused, match="both"):
        testrun.check_preconditions(output, "a bug", None)
    output.write_text("{}")
    with pytest.raises(testrun.Refused, match="never overwritten"):
        testrun.check_preconditions(output, None, None)


def test_training_windows_leave_out_the_first_day(files):
    windows = testrun.training_windows(files[2])
    t1, t2 = data.read_boundaries(files[2])
    assert windows["headline"][1] == t2
    assert windows["second"][1] == t1
    assert windows["headline"][0] == windows["second"][0]
    assert windows["headline"][0].day == 2


def test_pattern_counts_separate_unmatched_and_ambiguous_rows(files):
    _, t2 = data.read_boundaries(files[2])
    pattern = patterns.parse_patterns(files[0], t2)
    ids = pattern["row_id"].to_list()
    # Row 0 has two candidates, row 1 has none, every other row has one.
    candidates = pl.DataFrame(
        {"row_id": [ids[0], *ids[2:]], "len": [2, *[1] * len(ids[2:])]},
        schema={"row_id": pl.Int64, "len": pl.UInt32},
    )
    counts = testrun.pattern_counts(pattern, candidates, pattern["timestamp"].min())
    assert counts["rows_kept"] == pattern.height
    assert counts["rows_matching_no_transaction"] == 1
    assert counts["rows_matching_more_than_one"] == 1


def test_a_corrected_run_keeps_the_original_models(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.chdir(tmp_path)

    def fake_run(output, header, split, names, write, models_dir):
        seen.update(output=output, header=header, models_dir=models_dir)

    monkeypatch.setattr(testrun, "check_preconditions", lambda *a: {"run_commit": "abc"})
    monkeypatch.setattr(testrun, "check_pattern_file", lambda: None)
    monkeypatch.setattr(testrun, "run", fake_run)
    testrun.main(["--corrects", "a bug", "--changes", "a fix"])
    assert seen["models_dir"] == Path("models/attempt-1")
    assert seen["header"]["models_dir"] == "models/attempt-1"
    assert seen["header"]["label"].endswith("to fix a bug")
    assert seen["header"]["changes"] == "a fix"
    assert seen["output"] == Path(testrun.CORRECTED_PATH)
    # The folder exists before the run starts, so a crash cannot shift the numbering.
    assert Path("models/attempt-1").is_dir()


def test_dry_run_refuses_corrected_run_options():
    with pytest.raises(SystemExit):
        testrun.main(["--dry-run", "--corrects", "a bug"])


RUN_LOG_ENTRY = """## Run log

### Attempt 1 (crashed)
- Commit: `0123abc`
- Failure: out of memory
- Cause: the feature pass held two copies
- Fix: free the first copy
- Leftover temporary file: no
"""


def rerun_setup(tmp_path, monkeypatch, log=RUN_LOG_ENTRY, changed="src/mulenet/model.py"):
    document = tmp_path / "preregistration.md"
    document.write_text("**Code commit:** `0123abc`\n\n" + log)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data_sources.json").write_text('{"files": []}')
    monkeypatch.setattr(testrun, "check_split", lambda split: split)
    monkeypatch.setattr(testrun, "PREREGISTRATION", str(document))
    monkeypatch.setattr(testrun, "git", lambda *a: changed if a[0] == "diff" else "")
    monkeypatch.setattr(testrun, "refuse_li", lambda path: Path(path))
    monkeypatch.setattr(testrun, "check_windows", lambda *args, **kwargs: None)
    return tmp_path / "reports" / "test_results.json"


def test_a_leftover_temporary_file_stops_the_run(tmp_path, monkeypatch):
    output = rerun_setup(tmp_path, monkeypatch)
    output.parent.mkdir()
    output.with_name("test_results.json.tmp").write_text("{}")
    with pytest.raises(testrun.Refused, match="left over"):
        testrun.check_preconditions(output, None, None)


@pytest.mark.parametrize(
    ("log", "message"),
    [
        ("## Run log\n\nNo runs yet.\n", "needs an entry"),
        (
            RUN_LOG_ENTRY.replace("- Cause: the feature pass held two copies\n", ""),
            "needs an entry",
        ),
        (RUN_LOG_ENTRY.replace("`0123abc`", "unknown"), "does not name"),
        (RUN_LOG_ENTRY.replace("file: no", "file: maybe"), "yes or no"),
        (RUN_LOG_ENTRY.replace("- Leftover temporary file: no\n", ""), "needs an entry"),
        (RUN_LOG_ENTRY + "- Fix: a second fix\n", "given twice"),
        (RUN_LOG_ENTRY + "\n### Re-run after crash\n- Commit: `4567def`\n", "already has"),
    ],
)
def test_a_rerun_needs_one_complete_log_entry_and_only_once(tmp_path, monkeypatch, log, message):
    output = rerun_setup(tmp_path, monkeypatch, log)
    with pytest.raises(testrun.Refused, match=message):
        testrun.check_preconditions(output, None, None, True)


def test_a_rerun_allows_code_changes_and_records_both_commits(tmp_path, monkeypatch):
    output = rerun_setup(tmp_path, monkeypatch)
    (tmp_path / "models" / "attempt-1").mkdir(parents=True)
    monkeypatch.setattr(testrun, "sha256_file", lambda path: "x")
    monkeypatch.setattr(testrun, "PATTERNS_PATH", "HI-Small_Patterns.txt")
    (tmp_path / "data_sources.json").write_text(
        '{"files": [{"name": "HI-Small_Patterns.txt", "sha256": "x"}]}'
    )
    result = testrun.check_preconditions(output, None, None, True)
    assert result["first_attempt_commit"] == "0123abc"
    assert result["code_commit"] == "0123abc"
    # An ordinary run is refused once the run log records an attempt.
    with pytest.raises(testrun.Refused, match="earlier attempt"):
        testrun.check_preconditions(output, None, None)
    # A re-run is for a run that wrote nothing.
    output.parent.mkdir()
    (tmp_path / "reports" / "test_results.json").write_text("{}")
    with pytest.raises(testrun.Refused, match="no result was written"):
        testrun.check_preconditions(output, None, None, True)


def test_a_rerun_cannot_be_combined_with_a_corrected_run(tmp_path, monkeypatch):
    output = rerun_setup(tmp_path, monkeypatch)
    with pytest.raises(testrun.Refused, match="not a corrected run"):
        testrun.check_preconditions(output, "a bug", "a fix", True)
    with pytest.raises(SystemExit):
        testrun.main(["--rerun-after-crash", "--dry-run"])


def test_counts_are_checked_against_the_split_file(files, capsys):
    split = json.loads(files[2].read_text())
    split["splits"]["validation"]["laundering"] += 1
    files[2].write_text(json.dumps(split))
    with pytest.raises(testrun.CountMismatch, match="the split file has"):
        evaluate(files, "validation", ("second",))


def test_only_the_count_mismatch_message_is_shown(capsys):
    def mismatch():
        raise testrun.CountMismatch("expected 1 and observed 2")

    def other():
        raise ValueError("secret 1611")

    with pytest.raises(SystemExit):
        testrun.quietly(mismatch)
    assert "expected 1 and observed 2" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        testrun.quietly(other)
    assert "secret" not in capsys.readouterr().err


def test_off_minute_timestamps_skip_only_the_strict_minute_detection(files, monkeypatch):
    monkeypatch.setattr(testrun, "misaligned_rows", lambda timestamps: 3)
    model = evaluate(files, "validation", ("second",))["models"]["second"]
    assert model["time_to_detection"]["strict_minute"] == {
        "time_to_detection": "not computed",
        "non_whole_minute_rows": 3,
    }
    assert "all_attempts" in model["time_to_detection"]["primary"]
    assert set(model["model_files"]) == {"primary"}
    assert set(model["model_files"]["primary"]) == {f"seed_{n}" for n in range(5)}
    assert model["strict_minute_threshold"] is None
    assert model["classification"]["f1"] == model["seed_f1"]["values"][0]


def test_a_corrected_run_is_stopped_by_the_results_files_leftover_too(tmp_path, monkeypatch):
    rerun_setup(tmp_path, monkeypatch, log="## Run log\n\nNo runs yet.\n")
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "test_results.json").write_text("{}")
    (reports / "test_results.json.tmp").write_text("{}")
    with pytest.raises(testrun.Refused, match="left over"):
        testrun.check_preconditions(reports / "test_results_corrected.json", "a bug", "a fix")


def test_a_plain_run_needs_an_empty_run_log(tmp_path, monkeypatch):
    output = rerun_setup(tmp_path, monkeypatch, log="## Run log\n\nNo runs yet.\n", changed="")
    monkeypatch.setattr(testrun, "sha256_file", lambda path: "x")
    monkeypatch.setattr(testrun, "PATTERNS_PATH", "HI-Small_Patterns.txt")
    (tmp_path / "data_sources.json").write_text(
        '{"files": [{"name": "HI-Small_Patterns.txt", "sha256": "x"}]}'
    )
    assert testrun.check_preconditions(output, None, None)["code_commit"] == "0123abc"


def test_every_fitted_model_is_saved_and_hashed(files):
    model = evaluate(files, "validation", ("second",))["models"]["second"]["model_files"]
    assert set(model["primary"]) == {f"seed_{n}" for n in range(5)}
    assert model["strict_minute"]["sha256"]
    saved = sorted(p.name for p in (files[3] / "models").glob("*.txt"))
    assert len(saved) == 6


def test_attempts_keep_their_models_apart_and_never_overwrite(tmp_path):
    assert testrun.next_attempt_dir(tmp_path) == tmp_path / "attempt-1"
    (tmp_path / "attempt-1").mkdir()
    (tmp_path / "attempt-3").mkdir()
    (tmp_path / "attempt-x").mkdir()
    assert testrun.next_attempt_dir(tmp_path) == tmp_path / "attempt-4"

    class Booster:
        def save_model(self, path):
            Path(path).write_text("model")

    target = tmp_path / "attempt-4" / "m.txt"
    testrun.freeze(Booster(), target, exclusive=True)
    with pytest.raises(FileExistsError):
        testrun.freeze(Booster(), target, exclusive=True)
    testrun.freeze(Booster(), target)


def test_attempt_folders_limit_and_order_the_attempts(tmp_path, monkeypatch):
    output = rerun_setup(tmp_path, monkeypatch, log="## Run log\n\nNo runs yet.\n", changed="")
    (tmp_path / "models" / "attempt-1").mkdir(parents=True)
    with pytest.raises(testrun.Refused, match="earlier attempt exists"):
        testrun.check_preconditions(output, None, None)
    (tmp_path / "models" / "attempt-3").mkdir()
    with pytest.raises(testrun.Refused, match="Three attempts"):
        testrun.check_preconditions(output, None, None, True)


def test_unknown_code_commit_and_first_attempt_commit_are_refusals(tmp_path, monkeypatch):
    import subprocess

    output = rerun_setup(tmp_path, monkeypatch, changed="")

    def failing_git(*args):
        if args[0] in ("diff", "merge-base"):
            raise subprocess.CalledProcessError(1, "git")
        return ""

    monkeypatch.setattr(testrun, "git", failing_git)
    first_attempt = tmp_path / "models" / "attempt-1"
    first_attempt.mkdir(parents=True)
    with pytest.raises(testrun.Refused, match="not in this history"):
        testrun.check_preconditions(output, None, None, True)
    # An ordinary run is refused for a leftover folder, so remove it for the second half.
    first_attempt.rmdir()
    monkeypatch.undo()
    output = rerun_setup(tmp_path, monkeypatch, log="## Run log\n\nNo runs yet.\n")
    monkeypatch.setattr(testrun, "git", failing_git)
    with pytest.raises(testrun.Refused, match="not in this history"):
        testrun.check_preconditions(output, None, None)


def test_a_wrong_pattern_file_is_refused(tmp_path, monkeypatch):
    rerun_setup(tmp_path, monkeypatch)
    monkeypatch.setattr(testrun, "PATTERNS_PATH", "HI-Small_Patterns.txt")
    monkeypatch.setattr(testrun, "sha256_file", lambda path: "y")
    (tmp_path / "data_sources.json").write_text(
        '{"files": [{"name": "HI-Small_Patterns.txt", "sha256": "x"}]}'
    )
    with pytest.raises(testrun.Refused, match="does not match"):
        testrun.check_pattern_file()


def run_main(monkeypatch, tmp_path, *, preconditions, run):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(testrun, "check_preconditions", preconditions)
    monkeypatch.setattr(testrun, "run", run)
    return tmp_path / "models"


def test_a_refusal_before_any_test_data_is_not_an_attempt(tmp_path, monkeypatch):
    def refuse(*args):
        raise testrun.Refused("the pattern file does not match")

    models = run_main(monkeypatch, tmp_path, preconditions=refuse, run=lambda *a: None)
    with pytest.raises(testrun.Refused, match="does not match"):
        testrun.main([])
    assert not models.exists()


def test_a_failure_after_the_folder_is_an_attempt_and_shows_a_refusals_reason(
    tmp_path, monkeypatch, capsys
):
    def fail(*args):
        raise testrun.Refused("a reason without counts")

    models = run_main(monkeypatch, tmp_path, preconditions=lambda *a: {}, run=fail)
    with pytest.raises(SystemExit):
        testrun.main([])
    assert (models / "attempt-1").is_dir()
    assert "a reason without counts" in capsys.readouterr().err


def test_the_dry_run_reports_its_commit_and_keeps_its_models_apart(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(testrun, "git", lambda *a: "" if a[0] == "status" else "abc123")
    monkeypatch.setattr(
        testrun,
        "run",
        lambda output, header, split, names, write, models_dir: seen.update(
            header=header, models_dir=models_dir
        ),
    )
    testrun.main(["--dry-run"])
    assert seen["header"]["commit"] == "abc123"
    assert seen["header"]["working_tree_clean"] is True
    assert seen["models_dir"] == Path("models/dry-run")


def test_the_code_commit_must_exist_in_every_mode(tmp_path, monkeypatch):
    import subprocess

    output = rerun_setup(tmp_path, monkeypatch, log="## Run log\n\nNo runs yet.\n")

    def no_such_commit(*args):
        if args[0] == "cat-file":
            raise subprocess.CalledProcessError(1, "git")
        return ""

    monkeypatch.setattr(testrun, "git", no_such_commit)
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "test_results.json").write_text("{}")
    with pytest.raises(testrun.Refused, match="not in this history"):
        testrun.check_preconditions(tmp_path / "reports" / "c.json", "a bug", "a fix")
    assert output.exists()


def test_the_checked_paths_cover_code_ci_environment_and_definitions():
    assert {"src", "tests", ".github", ".python-version", "uv.lock"} <= set(testrun.CODE_PATHS)
    assert {"docs/model.md", "docs/features.md", "docs/evaluation_plan.md"} <= set(
        testrun.CODE_PATHS
    )


def test_a_training_window_reaching_the_period_is_a_refusal_before_the_folder(monkeypatch):
    t2 = datetime(2022, 9, 9)
    monkeypatch.setattr(testrun, "read_boundaries", lambda path: (datetime(2022, 9, 7), t2))
    monkeypatch.setattr(
        testrun, "training_windows", lambda path: {"headline": (t2, t2 + timedelta(days=1))}
    )
    with pytest.raises(testrun.Refused, match="overlap"):
        testrun.check_windows("test", ("headline",))
    testrun.check_windows("validation", ())


def test_a_crashed_corrected_run_is_not_retried(tmp_path, monkeypatch):
    rerun_setup(tmp_path, monkeypatch, log="## Run log\n\nNo runs yet.\n")
    monkeypatch.setattr(testrun, "check_pattern_file", lambda: None)
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "test_results.json").write_text("{}")
    corrected = reports / "test_results_corrected.json"
    (tmp_path / "models" / "attempt-1").mkdir(parents=True)
    # Only the original run exists: one corrected run is allowed.
    assert testrun.check_preconditions(corrected, "a bug", "a fix")["code_commit"] == "0123abc"
    # A second folder is a corrected run that crashed before writing its file.
    (tmp_path / "models" / "attempt-2").mkdir()
    with pytest.raises(testrun.Refused, match="more attempt folders"):
        testrun.check_preconditions(corrected, "a bug", "a fix")


def test_a_corrected_run_after_a_logged_rerun_has_two_folders_and_is_allowed(tmp_path, monkeypatch):
    log = RUN_LOG_ENTRY + "\n### Re-run after crash\n- Commit: `4567def`\n"
    rerun_setup(tmp_path, monkeypatch, log=log)
    monkeypatch.setattr(testrun, "check_pattern_file", lambda: None)
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "test_results.json").write_text("{}")
    corrected = reports / "test_results_corrected.json"
    for name in ("attempt-1", "attempt-2"):
        (tmp_path / "models" / name).mkdir(parents=True)
    assert testrun.check_preconditions(corrected, "a bug", "a fix")["code_commit"] == "0123abc"


def test_a_corrected_run_with_two_folders_and_no_logged_rerun_is_refused(tmp_path, monkeypatch):
    rerun_setup(tmp_path, monkeypatch, log="## Run log\n\nNo runs yet.\n")
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "test_results.json").write_text("{}")
    for name in ("attempt-1", "attempt-2"):
        (tmp_path / "models" / name).mkdir(parents=True)
    with pytest.raises(testrun.Refused, match="more attempt folders"):
        testrun.check_preconditions(reports / "c.json", "a bug", "a fix")


def test_a_crashed_rerun_is_not_retried(tmp_path, monkeypatch):
    output = rerun_setup(tmp_path, monkeypatch)
    for name in ("attempt-1", "attempt-2"):
        (tmp_path / "models" / name).mkdir(parents=True)
    with pytest.raises(testrun.Refused, match="exactly one crashed attempt"):
        testrun.check_preconditions(output, None, None, True)


def test_a_second_corrected_run_cannot_borrow_the_rerun_heading(tmp_path, monkeypatch):
    # The Re-run heading without a crash entry does not make room for a second folder.
    log = "## Run log\n\n### Re-run after crash\n- Commit: `4567def`\n"
    rerun_setup(tmp_path, monkeypatch, log=log)
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "test_results.json").write_text("{}")
    for name in ("attempt-1", "attempt-2"):
        (tmp_path / "models" / name).mkdir(parents=True)
    with pytest.raises(testrun.Refused, match="more attempt folders"):
        testrun.check_preconditions(reports / "c.json", "a bug", "a fix")


def test_a_rerun_needs_the_crashed_attempts_folder(tmp_path, monkeypatch):
    output = rerun_setup(tmp_path, monkeypatch)
    with pytest.raises(testrun.Refused, match="exactly one crashed attempt"):
        testrun.check_preconditions(output, None, None, True)
