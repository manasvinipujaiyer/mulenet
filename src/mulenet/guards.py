"""Checks that every data loader runs before it opens a file."""

import os
from pathlib import Path

# LI-Small is reserved for v2. "li_" also covers derived file names.
REFUSED_PREFIXES = ("li-", "li_")

SPLITS = ("train", "validation", "test")
OPEN_TEST_VARIABLE = "MULENET_OPEN_TEST"


class RefusedDatasetError(ValueError):
    """Raised for a file that v1 must never load."""


class TestSplitLockedError(PermissionError):
    """Raised when the test split is requested while it is locked."""

    __test__ = False  # Not a test class, whatever pytest makes of the name.


def check_split(split: str) -> str:
    """Return the split name, refusing "test" unless MULENET_OPEN_TEST is exactly "1"."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}. Choose one of {SPLITS}.")
    if split == "test" and os.environ.get(OPEN_TEST_VARIABLE) != "1":
        raise TestSplitLockedError(
            f"The test split is locked. Only an agreed run may set {OPEN_TEST_VARIABLE}=1."
        )
    return split


def refuse_li(path: str | os.PathLike[str]) -> Path:
    """Return the path, or refuse it if it names an LI file (directly or through a link)."""
    path = Path(path)
    for name in (path.name, path.resolve().name):
        if name.lower().startswith(REFUSED_PREFIXES):
            raise RefusedDatasetError(
                f"Refusing {name!r}: LI files are reserved for v2 and must not be loaded."
            )
    return path
