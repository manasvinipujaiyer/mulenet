"""Loaders for the converted transactions."""

import json
from datetime import datetime
from pathlib import Path

import polars as pl

from mulenet.guards import check_split, refuse_li
from mulenet.split import split_predicates

PARQUET_PATH = "data/interim/hi_small.parquet"
SPLIT_PATH = "splits/split_v1.json"
LABEL_COLUMN = "is_laundering"


def read_boundaries(split_path: str | Path = SPLIT_PATH) -> tuple[datetime, datetime]:
    """The committed ``t1`` and ``t2``."""
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    return datetime.fromisoformat(split["t1"]), datetime.fromisoformat(split["t2"])


def load_split(
    split: str, parquet_path: str | Path = PARQUET_PATH, split_path: str | Path = SPLIT_PATH
) -> pl.LazyFrame:
    """The transactions of one split, with labels. "test" is locked by default."""
    check_split(split)
    parquet_path = refuse_li(parquet_path)
    t1, t2 = read_boundaries(split_path)
    return pl.scan_parquet(parquet_path).filter(split_predicates(t1, t2)[split])


def scan_history(
    split: str, parquet_path: str | Path = PARQUET_PATH, split_path: str | Path = SPLIT_PATH
) -> pl.LazyFrame:
    """Every transaction up to the end of a split, without labels.

    This is what features for that split may look at: its own rows and all
    earlier ones. "test" is locked by default.
    """
    check_split(split)
    parquet_path = refuse_li(parquet_path)
    t1, t2 = read_boundaries(split_path)
    frame = pl.scan_parquet(parquet_path).select(pl.exclude(LABEL_COLUMN))
    end = {"train": t1, "validation": t2, "test": None}[split]
    return frame if end is None else frame.filter(pl.col("timestamp") < end)


def scan_unlabelled(parquet_path: str | Path = PARQUET_PATH) -> pl.LazyFrame:
    """Every transaction without its label, for descriptive statistics over all days."""
    return pl.scan_parquet(refuse_li(parquet_path)).drop(LABEL_COLUMN)
