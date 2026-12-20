"""Packs never hold, and pack-building code never reads, a label or a true pattern."""

import ast
import json
from pathlib import Path

import polars as pl
from alertpilot_helpers import HASH, T2, alert_row, at, frame, tx

from mulenet import data, patterns
from mulenet.alertpilot import packs
from mulenet.model import KEPT_FEATURES

SOURCE = Path(packs.__file__)
BANNED_IMPORTS = {"mulenet.patterns", "mulenet.alertpilot.answer_key"}
BANNED_NAMES = {"load_split", "build_patterns", "parse_patterns", "LABEL_COLUMN"}
BANNED_WORDS = ("laundering", "label", "pattern", "attempt")


def test_pack_building_code_imports_no_label_or_pattern_code():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    imported, names = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.add(node.module)
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.Import):
            imported |= {alias.name for alias in node.names}
        elif isinstance(node, ast.Name):
            names.add(node.id)
    assert not imported & BANNED_IMPORTS
    assert not names & BANNED_NAMES
    assert "is_laundering" not in SOURCE.read_text(encoding="utf-8")


def test_building_packs_reads_no_label_and_no_pattern_file(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("pack building must not read labels or patterns")

    for module, name in [
        (data, "load_split"),
        (patterns, "build_patterns"),
        (patterns, "parse_patterns"),
    ]:
        monkeypatch.setattr(module, name, refuse)
    original = Path.read_text

    def guarded(path, *args, **kwargs):
        if "Patterns" in path.name:
            raise AssertionError("the pattern file must not be read")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded)
    rows = [alert_row(), tx(1, at(-5), "A", "C")]
    alerts = (
        frame(rows)
        .filter(pl.col("tx_index") == 100)
        .select("tx_index", "timestamp")
        .with_columns(
            day=pl.col("timestamp").dt.date(),
            score=pl.lit(0.9),
            rank=pl.lit(1),
            **{name: pl.lit(0.0) for name in KEPT_FEATURES},
        )
    )
    assert "is_laundering" not in alerts.columns
    built = packs.build_packs(alerts, frame(rows), T2, HASH)
    text = json.dumps(built).lower()
    assert not any(word in text for word in BANNED_WORDS)
