"""Week 18: draft with v2 and v3, and give each v3 draft at most one retry.

The retry sends the model its own reply and the claims the checker marked unsupported or
uncheckable, and asks for a corrected draft. Pattern claims are not listed: they are uncheckable
whatever they say. There is no retry for a format failure (it has no claims), none when the
corrected prompt would not fit in the context, and a retry that is itself a format failure is
dropped in favour of the first draft. All three are counted. No label or answer key is read.

Run from the repository root, with Ollama running:

- ``uv run python -m mulenet.alertpilot.improve --set dev``: v3 and the retry on 5 development
  packs, to check the design.
- ``uv run python -m mulenet.alertpilot.improve --freeze``: record the hashes of what is frozen.
- ``uv run python -m mulenet.alertpilot.improve --set fresh``: v2, v3 and the retry on the fresh
  packs, once. ``--resume`` finishes an interrupted run.
"""

import argparse
import hashlib
import json
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

from mulenet.alertpilot import drafts, llm
from mulenet.alertpilot.schema import validate_pack
from mulenet.alertpilot.summary_schema import SUMMARY_SCHEMA_V3
from mulenet.alertpilot.verify import SUPPORTED, check_claim
from mulenet.runtime import peak_memory_mb, sha256_file, write_json

MODEL = "phi4-mini:latest"
DEV_DIR = "data/alertpilot/packs_validation"
FRESH_DIR = "data/alertpilot/packs_fresh"
OUTPUT = {"dev": "data/alertpilot/w18_dev", "fresh": "data/alertpilot/w18_fresh"}
FROZEN_PATH = "src/mulenet/alertpilot/frozen_w18.json"
HERE = Path(__file__).parent
FROZEN_FILES = (
    "prompts/summary_v2.md",
    "prompts/summary_v3.md",
    "prompt.py",
    "summary_schema.py",
    "schema.py",
    "verify.py",
    "filtering.py",
    "drafts.py",
    "improve.py",
)
# Room kept for the feedback message when deciding whether a retry fits.
FEEDBACK_TOKENS = 600
REASONS = {
    "missing_cite": "cites something that is not in the pack",
    "amount_mismatch": "the amount is not the one in what it cites",
    "currency_mismatch": "the currency is not the one in what it cites",
    "time_mismatch": "the time does not match what it cites",
    "account_mismatch": "the account is not in what it cites",
    "count_mismatch": "the count is not the one in what it cites",
    "flow_mismatch": "the two accounts are not the sender and receiver of that transaction",
    "no_cited_row": "cites nothing that holds such a value",
    "unparsed": "the value is not written in a form that can be checked",
}


def frozen_hashes() -> dict:
    schema = json.dumps(SUMMARY_SCHEMA_V3, sort_keys=True).encode("utf-8")
    return {
        "schema_v3": hashlib.sha256(schema).hexdigest(),
        **{name: sha256_file(HERE / name) for name in FROZEN_FILES},
    }


def check_frozen(path: str | Path = FROZEN_PATH) -> dict:
    """The frozen hashes, after checking that nothing has changed since they were recorded."""
    recorded = json.loads(Path(path).read_text(encoding="utf-8"))
    now = frozen_hashes()
    changed = sorted(k for k in now if recorded.get(k) != now[k])
    if changed:
        raise ValueError(f"Changed since the freeze: {', '.join(changed)}. Nothing is run.")
    return recorded


def rejected(record: dict, pack: dict) -> list[tuple[dict, str]]:
    """The claims to send back, each with the checker's reason."""
    if not record["draft"]:
        return []
    found = [(c, check_claim(c, pack)) for c in record["draft"]["claims"]]
    return [
        (claim, result["reason"])
        for claim, result in found
        if result["verdict"] != SUPPORTED and result["reason"] != "pattern"
    ]


def feedback(claims: list[tuple[dict, str]]) -> str:
    lines = [f"- {json.dumps(c, ensure_ascii=False)}: {REASONS[reason]}" for c, reason in claims]
    return (
        "A check of your claims against the pack failed for these:\n"
        + "\n".join(lines)
        + "\nReply with the whole corrected JSON object, with the same three keys. Correct each "
        "of these claims from the pack, or leave it out, and keep the summary to your claims."
    )


def retry_one(record: dict, pack: dict, chat: Callable[..., dict], model: str) -> dict:
    """The v3 result after at most one retry. ``retry`` says what happened."""
    bad = rejected(record, pack)
    if not bad:
        return {**record, "retry": "not needed", "retry_seconds": 0.0}
    used = (record["prompt_tokens"] or 0) + (record["output_tokens"] or 0)
    if used + FEEDBACK_TOKENS + drafts.NUM_PREDICT > drafts.NUM_CTX:
        return {**record, "retry": "skipped: would not fit the context", "retry_seconds": 0.0}
    messages = [
        *drafts.messages_for(pack, "v3"),
        {"role": "assistant", "content": record["raw_output"]},
        {"role": "user", "content": feedback(bad)},
    ]
    second = drafts.ask(messages, record["tx_index"], chat, model, "v3")
    spent = {
        "retry_seconds": second["seconds"],
        "seconds": round(record["seconds"] + second["seconds"], 3),
    }
    if second["format_failure"]:
        return {**record, **spent, "retry": "failed format: first draft kept"}
    return {**second, **spent, "retry": "used"}


def saved_or(path: Path, make: Callable[[], dict]) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    record = make()
    write_json(path, record)
    return record


def run_packs(
    files: list[Path],
    out: str | Path,
    versions: tuple[str, ...],
    chat: Callable[..., dict] = llm.chat,
    model: str = MODEL,
) -> None:
    """Pack by pack: each version, then the v3 retry. Saved drafts are not drafted again."""
    out = Path(out)
    for number, file in enumerate(files, 1):
        pack = json.loads(file.read_text(encoding="utf-8"))
        validate_pack(pack)
        name = f"draft_{pack['alert']['tx_index']:07d}.json"
        done = {}
        for version in versions:
            saved = out / version / name
            done[version] = saved_or(saved, partial(drafts.draft_one, pack, chat, model, version))
        retry = partial(retry_one, done["v3"], pack, chat, model)
        final = saved_or(out / "v3_retry" / name, retry)
        times = " ".join(f"{v} {r['seconds']} s" for v, r in done.items())
        print(f"{number}/{len(files)} {times}, retry: {final['retry']}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--set", choices=("dev", "fresh"))
    action.add_argument("--freeze", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.freeze:
        write_json(FROZEN_PATH, frozen_hashes())
        print(f"Written: {FROZEN_PATH}")
        return
    fresh = args.set == "fresh"
    frozen = check_frozen() if fresh else None
    files = [f for f, _ in drafts.load_packs(FRESH_DIR if fresh else DEV_DIR)]
    if not fresh:
        files = drafts.pick_check_packs(files)
    out = Path(OUTPUT[args.set])
    old = list(out.glob("*/draft_*.json"))
    if fresh and old and not args.resume:
        raise FileExistsError(f"{out} holds drafts. The fresh run is made once; use --resume.")
    if not fresh:
        for path in old:
            path.unlink()
    swap_before = drafts.swap_used_mib()
    start = time.perf_counter()
    with llm.MemorySampler() as sampler:
        run_packs(files, out, ("v2", "v3") if fresh else ("v3",))
        placed = drafts.placement(llm.loaded_models(), MODEL)
    write_json(
        out / "run.json",
        {
            "model": drafts.model_facts(MODEL),
            "settings": {
                **drafts.OPTIONS,
                "server_environment": drafts.SERVER_ENVIRONMENT,
                "order": "pack by pack: " + ("v2, v3, retry" if fresh else "v3, retry"),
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
