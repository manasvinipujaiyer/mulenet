"""Week 19: draft the test-period packs with v2, v3 and the v3 retry, once each.

This runs the version frozen in Week 18 through ``improve.run_packs`` without changing it. Before
anything is drafted it refuses to start if a frozen file has changed, if the model or any setting
differs from the Week 18 run recorded in ``reports/week18_results.json``, or if the packs are not
the 200 test-period packs. No label or answer key is read.

Run from the repository root, with Ollama started with the declared settings (``w19.sh`` does it):
``uv run python -m mulenet.alertpilot.batch``. ``--resume`` finishes an interrupted run: saved
drafts are kept and nothing else changes.
"""

import argparse
import json
import time
from pathlib import Path

from mulenet.alertpilot import drafts, improve, llm
from mulenet.alertpilot.schema import validate_pack
from mulenet.runtime import peak_memory_mb, write_json

PACKS_DIR = "data/alertpilot/packs_test"
OUT_DIR = "data/alertpilot/w19_batch"
WEEK18_REPORT = "reports/week18_results.json"
EXPECTED_PACKS = 200
MODEL_FIELDS = ("tag", "digest", "quantization", "parameter_size")


def check_setup(week18: dict, facts: dict, options: dict, environment: dict) -> None:
    """Raise unless the model and every setting are those of the Week 18 run."""
    run = week18["run"]
    for name in MODEL_FIELDS:
        if facts.get(name) != run["model"][name]:
            raise ValueError(f"The model's {name} is not the Week 18 one. Nothing is run.")
    for name, value in options.items():
        if run["settings"].get(name) != value:
            raise ValueError(f"The setting {name} is not the Week 18 one. Nothing is run.")
    if run["settings"]["server_environment"] != environment:
        raise ValueError("The declared server environment is not the Week 18 one. Nothing is run.")


def check_packs(packs: list[dict], expected: int = EXPECTED_PACKS) -> None:
    """The packs are the expected number of valid test-period packs, each alert once."""
    if len(packs) != expected:
        raise ValueError(f"Expected {expected} packs, found {len(packs)}. Nothing is run.")
    for pack in packs:
        validate_pack(pack)
        if pack["split"] != "test":
            raise ValueError("A pack is not a test-period pack. Nothing is run.")
    if len({p["alert"]["tx_index"] for p in packs}) != len(packs):
        raise ValueError("An alert has more than one pack. Nothing is run.")


def refuse_rerun(out: str | Path, resume: bool) -> None:
    """A second run of the batch is a resume, never a fresh start."""
    if list(Path(out).glob("*/draft_*.json")) and not resume:
        raise FileExistsError(f"{out} holds drafts. The batch is run once; use --resume.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    frozen = improve.check_frozen()
    loaded = drafts.load_packs(PACKS_DIR)
    check_packs([pack for _, pack in loaded])
    out = Path(OUT_DIR)
    refuse_rerun(out, args.resume)
    week18 = json.loads(Path(WEEK18_REPORT).read_text(encoding="utf-8"))
    facts = drafts.model_facts(improve.MODEL)
    check_setup(week18, facts, drafts.OPTIONS, drafts.SERVER_ENVIRONMENT)
    files = [file for file, _ in loaded]
    swap_before = drafts.swap_used_mib()
    start = time.perf_counter()
    with llm.MemorySampler() as sampler:
        improve.run_packs(files, out, ("v2", "v3"))
        placed = drafts.placement(llm.loaded_models(), improve.MODEL)
    write_json(
        out / "run.json",
        {
            "model": drafts.model_facts(improve.MODEL),
            "settings": {
                **drafts.OPTIONS,
                "server_environment": drafts.SERVER_ENVIRONMENT,
                "order": "pack by pack: v2, v3, retry",
            },
            "frozen": frozen,
            "resumed": args.resume,
            "total_seconds_wall": round(time.perf_counter() - start, 1),
            "memory": {
                "llm_server_peak_mib": round(sampler.peak_mib, 1),
                "our_process_peak_mib": peak_memory_mb(),
                "swap_used_mib_before": swap_before,
                "swap_used_mib_after": drafts.swap_used_mib(),
            },
            "placement": placed,
        },
    )
    print(f"Written: {out}")


if __name__ == "__main__":
    main()
