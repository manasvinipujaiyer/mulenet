"""The fresh set: ranks 101-200, and never an alert of the development set."""

import ast
from pathlib import Path

import polars as pl
import pytest

from mulenet.alertpilot import fresh


def ranked():
    return pl.DataFrame({"tx_index": list(range(1, 251)), "rank": list(range(1, 251))})


def test_only_ranks_101_to_200_are_kept():
    alerts = fresh.fresh_alerts(ranked(), set(range(1, 101)))
    assert alerts["rank"].to_list() == list(range(101, 201))


def test_a_ranking_that_does_not_reproduce_the_development_alerts_is_refused():
    with pytest.raises(ValueError, match="development"):
        fresh.fresh_alerts(ranked(), set(range(2, 102)))


def test_the_fresh_builder_imports_no_label_or_pattern_code():
    source = Path(fresh.__file__).read_text(encoding="utf-8")
    imported = {n.module for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ImportFrom)}
    assert not imported & {"mulenet.patterns", "mulenet.alertpilot.answer_key"}
    assert "is_laundering" not in source and "load_split" not in source
