"""Checks that every data loader runs before it opens a file."""

import os
from pathlib import Path

# LI-Small is reserved for v2. "li_" also covers derived file names.
REFUSED_PREFIXES = ("li-", "li_")


class RefusedDatasetError(ValueError):
    """Raised for a file that v1 must never load."""


def refuse_li(path: str | os.PathLike[str]) -> Path:
    """Return the path, or refuse it if it names an LI file (directly or through a link)."""
    path = Path(path)
    for name in (path.name, path.resolve().name):
        if name.lower().startswith(REFUSED_PREFIXES):
            raise RefusedDatasetError(
                f"Refusing {name!r}: LI files are reserved for v2 and must not be loaded."
            )
    return path
