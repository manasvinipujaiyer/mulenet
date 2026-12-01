"""Small helpers for run reports: peak memory, file hashes and JSON output."""

import hashlib
import json
import os
import resource
import sys
from pathlib import Path


def maxrss_to_mb(max_rss: int, platform: str) -> float:
    """Convert ``ru_maxrss`` to MiB. It is in bytes on macOS and kilobytes on Linux."""
    bytes_per_unit = 1 if platform == "darwin" else 1024
    return max_rss * bytes_per_unit / (1024 * 1024)


def peak_memory_mb() -> float:
    """Highest resident memory of this process so far, in MiB."""
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(maxrss_to_mb(max_rss, sys.platform), 1)


def sha256_file(path: str | os.PathLike[str]) -> str:
    """SHA-256 of a file, read in chunks."""
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path: str | os.PathLike[str], data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
