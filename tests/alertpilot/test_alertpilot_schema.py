"""Every pack must validate against the fixed schema, and the schema is closed."""

import copy

import pytest
from alertpilot_helpers import ALERT_TIME, alert_row, at, pack_for, tx

from mulenet.alertpilot.schema import PACK_SCHEMA, SCHEMA_VERSION, validate_pack


def a_pack():
    rows = [alert_row(), tx(1, at(-5), "A", "C"), tx(2, at(5), "D", "B"), tx(3, at(6), "A", "A")]
    return pack_for(rows)


def test_a_built_pack_validates():
    pack = a_pack()
    validate_pack(pack)
    assert pack["schema_version"] == SCHEMA_VERSION
    assert pack["alert"]["timestamp"] == ALERT_TIME.isoformat()


def test_the_schema_names_exactly_the_documented_top_level_keys():
    assert set(PACK_SCHEMA["properties"]) == {
        "schema_version",
        "split",
        "rules",
        "alert",
        "accounts",
    }
    assert PACK_SCHEMA["additionalProperties"] is False


@pytest.mark.parametrize(
    "path, key",
    [
        ((), "is_laundering"),
        (("alert",), "label"),
        (("alert",), "pattern_type"),
        (("accounts", 0), "attempt_id"),
        (("accounts", 0, "context", "before", 0), "is_laundering"),
        (("accounts", 1, "counts"), "pattern"),
    ],
)
def test_a_label_or_pattern_key_anywhere_fails_validation(path, key):
    pack = a_pack()
    node = pack
    for step in path:
        node = node[step]
    node[key] = True
    with pytest.raises(ValueError, match="unexpected key"):
        validate_pack(pack)


def test_missing_keys_and_wrong_types_fail():
    missing = a_pack()
    del missing["alert"]["score"]
    with pytest.raises(ValueError, match="missing 'score'"):
        validate_pack(missing)
    wrong = a_pack()
    wrong["alert"]["rank"] = "1"
    with pytest.raises(ValueError, match="expected integer"):
        validate_pack(wrong)
    boolean = a_pack()
    boolean["alert"]["tx_index"] = True
    with pytest.raises(ValueError, match="expected integer"):
        validate_pack(boolean)
    nulls = a_pack()
    nulls["alert"]["features"]["fan_in_1d"] = None
    validate_pack(nulls)  # A missing feature value is allowed.
    nulls["alert"]["features"]["fan_in_1d"] = "3"
    with pytest.raises(ValueError):
        validate_pack(nulls)


def test_validation_does_not_change_the_pack():
    pack = a_pack()
    before = copy.deepcopy(pack)
    validate_pack(pack)
    assert pack == before
