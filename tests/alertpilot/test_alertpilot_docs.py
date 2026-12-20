"""The worked example in docs/alertpilot.md must be what the code builds."""

import json
import re
from pathlib import Path

from alertpilot_helpers import pack_for
from example_rows import FEATURES, ROWS

from mulenet.alertpilot.schema import PACK_SCHEMA, validate_pack
from mulenet.model import KEPT_FEATURES

DOC = Path(__file__).resolve().parents[2] / "docs" / "alertpilot.md"


def documented_example() -> dict:
    text = DOC.read_text(encoding="utf-8")
    pattern = r"<!-- example:begin -->\n```json\n(.*?)\n```\n<!-- example:end -->"
    block = re.search(pattern, text, re.S)
    assert block, "The worked example block is missing."
    return json.loads(block[1])


def test_the_worked_example_is_what_the_code_builds():
    assert documented_example() == pack_for(ROWS, features=FEATURES)


def test_the_worked_example_validates_and_shows_the_rules():
    pack = documented_example()
    validate_pack(pack)
    sender, receiver = pack["accounts"]
    assert sender["counts"]["self_transfers"] == {"count": 1, "total_by_currency": {"USD": 3.0}}
    assert sender["counts"]["total_out_by_currency"] == {"USD": 325.5}
    assert [r["tx_index"] for r in receiver["context"]["before"]] == [9]


def test_the_documented_keys_match_the_schema():
    text = DOC.read_text(encoding="utf-8")
    for key in PACK_SCHEMA["properties"]:
        assert f"`{key}`" in text
    for name in KEPT_FEATURES:
        assert f"`{name}`" in text
