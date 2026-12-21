"""Packs never hold, and pack-building code never reads, a label or a true pattern."""

import ast
import json
import subprocess
import sys
from pathlib import Path

import polars as pl
from alertpilot_helpers import HASH, T2, alert_row, at, frame, tx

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


def test_packs_built_from_frames_hold_no_label_or_pattern_words():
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


def test_the_claim_checker_loads_no_label_pattern_or_answer_key_code():
    """Checked in a fresh interpreter, so indirect imports count too."""
    code = (
        "import sys, mulenet.alertpilot.verify, mulenet.alertpilot.verify_audit;"
        "bad = {'mulenet.patterns', 'mulenet.alertpilot.answer_key',"
        "'mulenet.alertpilot.draft_score'};"
        "print(sorted(bad & set(sys.modules)))"
    )
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert run.stdout.strip() == "[]"
    for name in ("verify.py", "verify_audit.py"):
        source = SOURCE.with_name(name).read_text(encoding="utf-8")
        assert not any(word in source for word in ("is_laundering", "KEY_PATH", "answer_key_"))


def test_week18_checking_code_loads_no_label_pattern_or_answer_key_code():
    code = (
        "import sys, mulenet.alertpilot.filtering, mulenet.alertpilot.results;"
        "bad = {'mulenet.patterns', 'mulenet.alertpilot.answer_key',"
        "'mulenet.alertpilot.draft_score', 'mulenet.alertpilot.fresh_score'};"
        "print(sorted(bad & set(sys.modules)))"
    )
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert run.stdout.strip() == "[]"
    for name in ("improve.py", "results.py", "filtering.py"):
        source = SOURCE.with_name(name).read_text(encoding="utf-8")
        banned = ("is_laundering", "answer_key", "draft_score", "load_split")
        assert not any(word in source.replace("No label or answer key", "") for word in banned)
