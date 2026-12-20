"""Hand-built transactions for the AlertPilot tests. No file and no real data."""

from datetime import datetime, timedelta

import polars as pl

from mulenet.alertpilot.packs import build_pack
from mulenet.model import KEPT_FEATURES

T2 = datetime(2022, 9, 9)
ALERT_TIME = datetime(2022, 9, 7, 12, 0)
HASH = "0" * 64
SCHEMA = {
    "tx_index": pl.Int64,
    "timestamp": pl.Datetime("us"),
    "from_account_key": pl.String,
    "to_account_key": pl.String,
    "amount_paid": pl.Float64,
    "payment_currency": pl.String,
    "amount_received": pl.Float64,
    "receiving_currency": pl.String,
    "payment_format": pl.String,
}


def at(minutes: float, base: datetime = ALERT_TIME) -> datetime:
    """The time ``minutes`` after (or, if negative, before) the alert."""
    return base + timedelta(minutes=minutes)


def tx(index, when, sender, receiver, paid=10.0, currency="USD", received=None, received_in=None):
    return {
        "tx_index": index,
        "timestamp": when,
        "from_account_key": sender,
        "to_account_key": receiver,
        "amount_paid": paid,
        "payment_currency": currency,
        "amount_received": paid if received is None else received,
        "receiving_currency": currency if received_in is None else received_in,
        "payment_format": "ACH",
    }


def frame(rows) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=SCHEMA)


def pack_for(rows, alert_index=100, cap=25, t2=T2, features=None):
    """The pack of the alert with ``alert_index``, built from ``rows`` alone."""
    row = next(r for r in rows if r["tx_index"] == alert_index)
    values = features or {name: float(number) for number, name in enumerate(KEPT_FEATURES)}
    alert = {**row, "day": row["timestamp"].date(), "score": 0.9, "rank": 1, **values}
    if features is None:
        alert["minutes_since_last_in"] = None
    return build_pack(alert, frame(rows), t2, HASH, cap)


def alert_row(**kwargs):
    """The alert itself: account A pays account B at the alert time."""
    return tx(100, ALERT_TIME, "A", "B", **kwargs)


def ids(rows) -> list[int]:
    return [r["tx_index"] for r in rows]


def minutes(rows) -> list:
    return [r["minutes_from_alert"] for r in rows]
