"""The made-up rows of the worked example in docs/alertpilot.md."""

from alertpilot_helpers import alert_row, at, tx

ROWS = [
    alert_row(paid=250.0),
    tx(7, at(-30), "C", "A", paid=40.0),
    tx(8, at(-5), "A", "A", paid=3.0),
    tx(9, at(-3), "A", "B", paid=250.0, currency="USD"),
    tx(12, at(7), "A", "E", paid=75.5),
    tx(13, at(60), "B", "F", paid=10.0, currency="EUR"),
]

FEATURES = {
    "fan_in_1d": 1.0,
    "fan_in_7d": 1.0,
    "fan_out_1d": 3.0,
    "fan_out_7d": 3.0,
    "minutes_since_last_in": 30.0,
    "inflow_share_left_24h": None,
    "is_self_transfer": 0.0,
}
