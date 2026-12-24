"""Week 18: identify the fresh drafts and packs, which are kept outside git, by SHA-256.

Adds ``draft_hashes`` and ``pack_hashes`` to ``reports/week18_results.json``: for each version (and
for the packs) a hash of every file and one combined hash. The combined hash is the SHA-256 of the
text ``<hash>  <file name>`` (two spaces, one line per file, sorted by file name, each line ending
in a newline). That is the output of ``shasum -a 256 draft_*.json`` (``alert_*.json`` for the
packs) run inside the folder. No label is read.

Run from the repository root, after ``results`` and ``fresh_score``:
``uv run python -m mulenet.alertpilot.draft_hashes``
"""

import hashlib
import json
from pathlib import Path

from mulenet.runtime import write_json

RUN_DIR = "data/alertpilot/w18_fresh"
PACKS_DIR = "data/alertpilot/packs_fresh"
DEVELOPMENT_DIR = "data/alertpilot/packs_validation"
REPORT_PATH = "reports/week18_results.json"
VERSIONS = ("v2", "v3", "v3_retry")


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hash_version(folder: str | Path, pattern: str = "draft_*.json") -> dict:
    """Every file's hash, and one hash over the sorted ``<hash>  <name>`` lines."""
    files = {p.name: file_hash(p) for p in sorted(Path(folder).glob(pattern))}
    listing = "".join(f"{digest}  {name}\n" for name, digest in files.items())
    combined = hashlib.sha256(listing.encode("utf-8")).hexdigest()
    return {"drafts": len(files), "combined_sha256": combined, "files": files}


def shared_alerts(fresh_dir: str | Path, development_dir: str | Path) -> int:
    """How many alerts have a pack in both folders."""
    names = lambda folder: {p.name for p in Path(folder).glob("alert_*.json")}  # noqa: E731
    return len(names(fresh_dir) & names(development_dir))


def main() -> None:
    report = json.loads(Path(REPORT_PATH).read_text(encoding="utf-8"))
    report["draft_hashes"] = {v: hash_version(f"{RUN_DIR}/{v}") for v in VERSIONS}
    packs = hash_version(PACKS_DIR, "alert_*.json")
    report["pack_hashes"] = {
        "packs": packs["drafts"],
        "shared_with_development_set": shared_alerts(PACKS_DIR, DEVELOPMENT_DIR),
        **{k: packs[k] for k in packs if k != "drafts"},
    }
    write_json(REPORT_PATH, report)
    for version, found in report["draft_hashes"].items():
        print(f"{version}: {found['drafts']} drafts, combined {found['combined_sha256']}")
    print(f"packs: {packs['drafts']} packs, combined {packs['combined_sha256']}")


if __name__ == "__main__":
    main()
