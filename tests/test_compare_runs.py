"""The side-by-side table matches both result files. Made-up values only."""

import json

from mulenet import compare_runs


def write(tmp_path, original, corrected):
    paths = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "table.md"
    paths[0].write_text(json.dumps(original))
    if corrected is not None:
        paths[1].write_text(json.dumps(corrected))
    return paths


def test_the_table_matches_both_files(tmp_path):
    original = {"commit": "abc", "models": {"headline": {"f1": 0.5, "seeds": [1, 2]}}}
    corrected = {"commit": "def", "models": {"headline": {"f1": 0.75, "seeds": [1, 2]}}, "new": 1}
    first, second, out = write(tmp_path, original, corrected)
    compare_runs.main(str(first), str(second), str(out))
    lines = out.read_text().splitlines()
    assert "| commit | abc | def |" in lines
    assert "| models.headline.f1 | 0.5 | 0.75 |" in lines
    assert "| models.headline.seeds | [1, 2] | [1, 2] |" in lines
    assert "| new | - | 1 |" in lines
    rows = [line for line in lines if line.startswith("| ") and "---" not in line][1:]
    assert len(rows) == 4


def test_nothing_is_written_without_a_corrected_run(tmp_path, capsys):
    first, second, out = write(tmp_path, {"a": 1}, None)
    assert compare_runs.main(str(first), str(second), str(out)) is None
    assert not out.exists()
    assert "nothing to compare" in capsys.readouterr().out


def test_an_empty_object_stays_in_the_table():
    assert compare_runs.flatten({"a": {}, "b": 1}) == {"a": "{}", "b": "1"}


def test_an_existing_table_is_never_replaced(tmp_path):
    import pytest

    first, second, out = write(tmp_path, {"a": 1}, {"a": 2})
    compare_runs.main(str(first), str(second), str(out))
    with pytest.raises(FileExistsError):
        compare_runs.main(str(first), str(second), str(out))
    assert compare_runs.flatten({}) == {"(whole file)": "{}"}
