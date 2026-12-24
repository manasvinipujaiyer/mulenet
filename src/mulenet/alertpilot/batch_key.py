"""Week 19: the answer key for the test-period packs. Never given to the LLM.

For each alert in the written test packs: its laundering label and, if it has one, its true
pattern type and attempt, from the pattern membership MuleNet's test run uses
(``mulenet.testrun.match_patterns``). The key is written once to
``data/alertpilot/answer_key_test.json`` (git-ignored) with a counts-only file beside it.

This is the only Week 19 module that reads test-period labels or the pattern file. It needs
``MULENET_OPEN_TEST=1``, which is set for this command and for the pack build only. The key is not
opened again until the measures are run, after every draft is saved.

Run from the repository root:
``MULENET_OPEN_TEST=1 uv run python -m mulenet.alertpilot.batch_key``
"""

import argparse
import time
from pathlib import Path

from mulenet.alertpilot import answer_key
from mulenet.data import PARQUET_PATH, SPLIT_PATH, load_split, read_boundaries
from mulenet.runtime import write_json
from mulenet.testrun import PATTERNS_PATH, check_pattern_file, match_patterns

PACKS_DIR = "data/alertpilot/packs_test"
KEY_PATH = "data/alertpilot/answer_key_test.json"
REPORT_PATH = "data/alertpilot/answer_key_test_counts.json"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--packs-dir", default=PACKS_DIR)
    parser.add_argument("--key", default=KEY_PATH)
    parser.add_argument("--report", default=REPORT_PATH)
    args = parser.parse_args(argv)
    if Path(args.key).exists():
        raise FileExistsError(f"{args.key} exists. The key is built once.")
    start = time.perf_counter()
    alerts = answer_key.read_alerts(args.packs_dir)
    check_pattern_file()
    _, t2 = read_boundaries(SPLIT_PATH)
    labels = (
        load_split("test", PARQUET_PATH, SPLIT_PATH).select("tx_index", "is_laundering").collect()
    )
    pattern, matches, _ = match_patterns(PATTERNS_PATH, "test", PARQUET_PATH, SPLIT_PATH, t2)
    membership = matches.join(
        pattern.select("row_id", "pattern_type", "attempt_id"), on="row_id", how="inner"
    )
    key = answer_key.build_key(alerts, labels, membership)
    write_json(args.key, {"split": "test", "alerts": key.to_dicts()})
    report = answer_key.summarise(key, time.perf_counter() - start)
    report["scope"] = "Counts only, for the test-period alerts. The key itself is not committed."
    write_json(args.report, report)
    print(f"Written: {key.height} alerts in {args.key} and {args.report}")


if __name__ == "__main__":
    main()
