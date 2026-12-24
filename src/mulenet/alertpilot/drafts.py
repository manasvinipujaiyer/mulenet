"""Step 5: draft a summary for each evidence pack with the local model, once per prompt version.

Settings are fixed in this file (see ``OPTIONS``): temperature 0, seed 0, a 12,288-token context,
a 1,024-token output cap, thinking off through Ollama's ``think`` field, and plain ``"json"``
format for v1. v2 sends the summary schema as the format and allows at most 8 claims.
The output is validated against the committed summary schema. Output that is not valid
JSON, does not match the schema, or was cut off at the output cap is a **format failure**, and
there are no retries. Nothing is scored: this module reads no label, pattern file or answer key.

Run from the repository root, with Ollama running and the model pulled:

- ``uv run python -m mulenet.alertpilot.drafts --check``: a setup check on 5 packs (the largest
  and four spread by size). It reports the server's memory, swap use and where the model sits,
  and writes nothing under ``reports/``.
- ``uv run python -m mulenet.alertpilot.drafts``: the reported run on all packs.
- ``--prompt-version``: ``v2`` (default) or ``v1``. Each version has its own drafts folder and
  report, so a v2 run leaves v1 as it was.
- ``--resume``: finish an interrupted run. Saved drafts are kept and only the missing packs are
  drafted. Pass the same ``--model`` as the interrupted run. Wall time, memory and placement in the
  report then cover the resumed part only.
"""

import argparse
import json
import re
import statistics
import subprocess
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from mulenet.alertpilot import llm
from mulenet.alertpilot.packs import PACKS_DIR
from mulenet.alertpilot.prompt import messages_for, prompt_path
from mulenet.alertpilot.schema import validate_pack
from mulenet.alertpilot.summary_schema import (
    NO_PATTERN,
    PATTERN_NAMES,
    SUMMARY_SCHEMA,
    SUMMARY_SCHEMA_V2,
    SUMMARY_SCHEMA_V3,
    parse_output,
    server_schema,
    summary_rule_problems,
)
from mulenet.runtime import peak_memory_mb, sha256_file, write_json

MODEL_TAG = "qwen3:4b"
NUM_CTX = 12288
NUM_PREDICT = 1024
SEED = 0
OPTIONS = {"temperature": 0, "seed": SEED, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT}
VERSIONS = {
    "v1": {
        "schema": SUMMARY_SCHEMA,
        "format": "json",
        "format_note": "json (plain JSON mode; schema checked by us)",
        "report": "reports/week16_drafts.json",
    },
    "v2": {
        "schema": SUMMARY_SCHEMA_V2,
        "format": server_schema(SUMMARY_SCHEMA_V2),
        "format_note": "JSON schema sent to Ollama without regex rules; full schema checked by us",
        "report": "reports/week16_drafts_v2.json",
    },
    "v3": {
        "schema": SUMMARY_SCHEMA_V3,
        "format": server_schema(SUMMARY_SCHEMA_V3),
        "format_note": "JSON schema sent to Ollama without regex rules; full schema checked by us",
        "report": "data/alertpilot/drafts_v3_report.json",
    },
}
DEFAULT_VERSION = "v2"
DATA_DIR = "data/alertpilot"
CHECK_PACKS = 5
THINKING_OFF = "off: request field think=false (Ollama), not only the prompt"
THINKING_ABSENT = "the model has no thinking capability; the think field is omitted from requests"
SERVER_ENVIRONMENT = {"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"}
SERVER_ENVIRONMENT_NOTE = (
    "set when the server is started, not in a request; declared here and checked in the server "
    "log by hand"
)
PROMPT_HISTORY = [
    {
        "state": "1: instructions and pack format, pack last in the user message",
        "sha256": "308eaf6ac27fc3117ec69b6ac20461424de5586dafdddc07d334f65b4a41c7b3",
        "outcome": "setup check: 5 of 5 replies copied the pack and were cut off",
    },
    {
        "state": "2: closing instruction added after the pack",
        "sha256": "6aa7c00bead2a7a4f8facc201312807a5698731f6072150d32665ce86d5ec73a",
        "outcome": "setup check: 2 of 5 copied the pack and were cut off",
    },
    {
        "state": "3: one example reply built from made-up data added (the file now)",
        "sha256": "1266839d494da573f995cc17e2841ebda73394517fe4b9878010a5e071b8be37",
        "outcome": "see this report",
    },
]
PROMPT_HISTORY_NOTE = (
    "states 1 and 2 were rebuilt from the file by removing the later additions, and were used "
    "in setup checks only; never in a reported run"
)


CHANGES_FROM_V1 = (
    "schema sent as the output format; at most 8 claims; cites always a list and 4 sentences "
    "asked for in the prompt. Made after seeing the v1 format failures on the same packs."
)


def spread(values: list[float]) -> dict:
    return {"min": min(values), "median": statistics.median(values), "max": max(values)}


def draft_one(
    pack: dict,
    chat: Callable[..., dict] = llm.chat,
    model: str = MODEL_TAG,
    version: str = DEFAULT_VERSION,
) -> dict:
    """Draft one summary. Returns the record that is saved: raw text, parse result, timings."""
    messages = messages_for(pack, version)
    return ask(messages, pack["alert"]["tx_index"], chat, model, version)


def ask(
    messages: list[dict],
    tx_index: int,
    chat: Callable[..., dict],
    model: str,
    version: str,
) -> dict:
    """Send ``messages`` once and return the record of the reply."""
    config = VERSIONS[version]
    start = time.perf_counter()
    reply = chat(messages, model, OPTIONS, format=config["format"])
    wall = time.perf_counter() - start
    text = reply.get("message", {}).get("content", "")
    done = reply.get("done_reason")
    parsed, failure = parse_output(text, config["schema"])
    if done == "length":
        parsed, failure = None, {"kind": "cut_off", "detail": f"reached {NUM_PREDICT} tokens"}
    load = reply.get("load_duration", 0) / 1e9
    return {
        "tx_index": tx_index,
        "prompt_tokens": reply.get("prompt_eval_count"),
        "output_tokens": reply.get("eval_count"),
        "done_reason": done,
        "seconds": round(wall - load, 3),
        "load_seconds": round(load, 3),
        "format_failure": failure,
        "summary_rule_problems": summary_rule_problems(parsed["summary"]) if parsed else None,
        "draft": parsed,
        "raw_output": text,
    }


def parse_swap_used_mib(text: str) -> float:
    """MiB used, from ``sysctl -n vm.swapusage`` (``total = 1024.00M  used = 3.25M ...``)."""
    found = re.search(r"used = ([\d.]+)([MG])", text)
    if not found:
        raise ValueError(f"Cannot read swap use from {text!r}")
    return float(found[1]) * (1024 if found[2] == "G" else 1)


def swap_used_mib() -> float:
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True)
    return parse_swap_used_mib(out.stdout)


def ollama_ps_text() -> str:
    return subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout


def placement(models: list[dict], model: str) -> dict:
    """Where Ollama holds the model: bytes in total and in GPU memory (``/api/ps``)."""
    for entry in models:
        if llm.full_tag(model) in (entry.get("name"), entry.get("model")):
            size, vram = entry.get("size", 0), entry.get("size_vram", 0)
            return {
                "size_bytes": size,
                "size_vram_bytes": vram,
                "fully_on_gpu": size > 0 and vram >= size,
                "context_length": entry.get("context_length"),
            }
    return {"loaded": False, "fully_on_gpu": False}


def pick_check_packs(files: list[Path], count: int = CHECK_PACKS) -> list[Path]:
    """The largest pack by file size, then packs spread evenly across the size order."""
    by_size = sorted(files, key=lambda f: (f.stat().st_size, f.name))
    steps = [round(i * (len(by_size) - 1) / (count - 1)) for i in range(count)]
    return [by_size[i] for i in sorted(set(steps))]


def failures_by_kind(records: list[dict]) -> dict:
    kinds = Counter(r["format_failure"]["kind"] for r in records if r["format_failure"])
    return {kind: kinds.get(kind, 0) for kind in ("invalid_json", "schema", "cut_off")}


def summarise(records: list[dict]) -> dict:
    """Counts and spreads over the records. No answer key is involved."""
    if not records:
        raise ValueError("No drafts to summarise.")
    ok = [r for r in records if r["draft"]]
    patterns = Counter(r["draft"]["pattern"] for r in ok)
    claims = [len(r["draft"]["claims"]) for r in ok]
    seconds = [r["seconds"] for r in records]
    problems = [r for r in ok if r["summary_rule_problems"]]
    return {
        "packs": len(records),
        "tokens_per_pack": {
            "prompt": spread([r["prompt_tokens"] for r in records]),
            "output": spread([r["output_tokens"] for r in records]),
        },
        "seconds_per_pack": {
            "median": statistics.median(seconds),
            "max": max(seconds),
            "excludes": "model load time of the first request",
        },
        "total_seconds_compute": round(sum(seconds), 1),
        "format_failures": {
            "total": len(records) - len(ok),
            "by_kind": failures_by_kind(records),
        },
        "valid_drafts": len(ok),
        "pattern_names": {name: patterns.get(name, 0) for name in (*PATTERN_NAMES, NO_PATTERN)},
        "claims_per_summary": spread(claims) if claims else None,
        "valid_drafts_breaking_sentence_rules": len(problems),
    }


def load_packs(packs_dir: str | Path) -> list[tuple[Path, dict]]:
    files = sorted(Path(packs_dir).glob("alert_*.json"))
    if not files:
        raise FileNotFoundError(f"No packs in {packs_dir}.")
    return [(f, json.loads(f.read_text(encoding="utf-8"))) for f in files]


def run(
    files: list[Path],
    out_dir: str | Path,
    chat: Callable[..., dict] = llm.chat,
    model: str = MODEL_TAG,
    resume: bool = False,
    version: str = DEFAULT_VERSION,
) -> list[dict]:
    """Draft each pack in turn and save one JSON file per pack. Packs are validated first.

    With ``resume``, a pack that already has a saved draft is read back and not drafted again.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not resume:
        for old in out_dir.glob("draft_*.json"):
            old.unlink()
    records = []
    for file in files:
        pack = json.loads(file.read_text(encoding="utf-8"))
        validate_pack(pack)
        saved = out_dir / f"draft_{pack['alert']['tx_index']:07d}.json"
        if resume and saved.exists():
            records.append(json.loads(saved.read_text(encoding="utf-8")))
            continue
        record = draft_one(pack, chat, model, version)
        write_json(out_dir / f"draft_{record['tx_index']:07d}.json", record)
        records.append(record)
        print(f"{len(records)}/{len(files)} tx {record['tx_index']}: {record['seconds']} s")
    return records


def model_facts(model: str) -> dict:
    info = llm.request("/api/show", {"model": model})
    return {
        "tag": model,
        "digest": llm.installed_digest(model),
        "quantization": info.get("details", {}).get("quantization_level"),
        "parameter_size": info.get("details", {}).get("parameter_size"),
        "licence_text_starts": info.get("license", "").strip().splitlines()[0].strip(),
        "ollama_version": llm.request("/api/version").get("version"),
    }


def settings(model: str = MODEL_TAG, version: str = DEFAULT_VERSION) -> dict:
    return {
        **OPTIONS,
        "thinking": THINKING_OFF if llm.thinking_supported(model) else THINKING_ABSENT,
        "format": VERSIONS[version]["format_note"],
        "retries": 0,
        "prompt_version": version,
        "prompt_sha256": sha256_file(prompt_path(version)),
        **(
            {"prompt_history": PROMPT_HISTORY, "prompt_history_note": PROMPT_HISTORY_NOTE}
            if version == "v1"
            else {"changes_from_v1": CHANGES_FROM_V1}
        ),
        "server_environment": SERVER_ENVIRONMENT,
        "server_environment_note": SERVER_ENVIRONMENT_NOTE,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--packs-dir", default=PACKS_DIR)
    parser.add_argument("--check", action="store_true", help="setup check on 5 packs")
    parser.add_argument("--model", default=MODEL_TAG)
    parser.add_argument("--resume", action="store_true", help="keep saved drafts, do the rest")
    parser.add_argument("--prompt-version", choices=sorted(VERSIONS), default=DEFAULT_VERSION)
    args = parser.parse_args(argv)
    version = args.prompt_version
    check_report = f"{DATA_DIR}/setup_check_{version}.json"
    report = VERSIONS[version]["report"]
    args.model = llm.full_tag(args.model)
    files = [f for f, _ in load_packs(args.packs_dir)]
    if args.check:
        files = pick_check_packs(files)
    out_dir = f"{DATA_DIR}/{'setup_check' if args.check else 'drafts'}_{version}"
    kept = len(list(Path(out_dir).glob("draft_*.json"))) if args.resume else 0
    swap_before = swap_used_mib()
    start = time.perf_counter()
    with llm.MemorySampler() as sampler:
        records = run(files, out_dir, model=args.model, resume=args.resume, version=version)
        loaded = placement(llm.loaded_models(), args.model)
        ps_text = ollama_ps_text()
    swap_after = swap_used_mib()
    result = {
        "model": model_facts(args.model),
        "settings": settings(args.model, version),
        **summarise(records),
        "total_seconds_wall": round(time.perf_counter() - start, 1),
        "memory": {
            "llm_server_peak_mib": round(sampler.peak_mib, 1),
            "llm_server_note": "resident memory of the ollama processes, sampled every 0.5 s",
            "our_process_peak_mib": peak_memory_mb(),
            "swap_used_mib_before": swap_before,
            "swap_used_mib_after": swap_after,
        },
        "placement": loaded,
        "ollama_ps": ps_text,
    }
    if args.resume:
        result["resumed"] = {
            "drafts_kept_from_earlier_run": kept,
            "note": "total_seconds_wall, memory and placement cover the resumed part only",
        }
    if args.check:
        stop = [] if loaded.get("fully_on_gpu") else ["model is not fully on the GPU"]
        result["stop_conditions_met"] = stop
        result["memory"]["swap_growth_mib"] = round(swap_after - swap_before, 2)
        write_json(check_report, result)
        print(ps_text)
        print(json.dumps({k: result[k] for k in ("memory", "placement", "format_failures")}))
        print(f"Stop conditions: {stop or 'none'} (time per pack is judged by hand).")
        print(f"Written: {check_report}")
    else:
        write_json(report, result)
        print(f"Written: {len(records)} drafts in {out_dir} and {report}")


if __name__ == "__main__":
    main()
