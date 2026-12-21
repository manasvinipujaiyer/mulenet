"""Step 1: how many tokens each evidence pack takes, with the model's own tokenizer.

Ollama has no tokenizer endpoint, so a pack is counted by sending the real prompt with a limit of
one output token and reading ``prompt_eval_count`` from the reply. That count is the full prompt
(the system prompt, the chat template and the pack) even when the server serves part of it from
its prompt cache: a repeated request reports the same total, with the cached part also shown in
``prompt_eval_cached_count``. ``measure`` checks this on the first pack.

The prompt overhead is the same request with an empty pack (``{}``). Nothing here reads a label, a
pattern file or the answer key.

Run from the repository root, with Ollama running and the model pulled:
``uv run python -m mulenet.alertpilot.tokens``
"""

import argparse
import json
import statistics
from collections.abc import Callable
from pathlib import Path

from mulenet.alertpilot import llm
from mulenet.alertpilot.packs import PACKS_DIR
from mulenet.alertpilot.prompt import build_messages
from mulenet.runtime import write_json

MODEL_TAG = "qwen3:4b"
TOKENS_PATH = "data/alertpilot/tokens_v1.json"
MEASURE_CONTEXT = 16384


class Truncated(RuntimeError):
    """The prompt filled the context window, so its token count is not the real one."""


def count_prompt_tokens(
    pack: dict,
    chat: Callable[..., dict] = llm.chat,
    model: str = MODEL_TAG,
    num_ctx: int = MEASURE_CONTEXT,
) -> int:
    reply = chat(
        build_messages(pack),
        model,
        {"temperature": 0, "seed": 0, "num_ctx": num_ctx, "num_predict": 1},
    )
    count = reply["prompt_eval_count"]
    if count >= num_ctx - 1:
        raise Truncated(f"A prompt of at least {count} tokens fills a context of {num_ctx}.")
    return count


def spread(values: list[int]) -> dict:
    return {"min": min(values), "median": statistics.median(values), "max": max(values)}


def measure(
    packs_dir: str | Path,
    chat: Callable[..., dict] = llm.chat,
    model: str = MODEL_TAG,
    num_ctx: int = MEASURE_CONTEXT,
) -> dict:
    """Prompt tokens of every pack, and the overhead of the prompt without a pack."""
    files = sorted(Path(packs_dir).glob("alert_*.json"))
    if not files:
        raise FileNotFoundError(f"No packs in {packs_dir}.")
    overhead = count_prompt_tokens({}, chat, model, num_ctx)
    totals = {}
    for number, file in enumerate(files):
        pack = json.loads(file.read_text(encoding="utf-8"))
        count = count_prompt_tokens(pack, chat, model, num_ctx)
        if number == 0 and count_prompt_tokens(pack, chat, model, num_ctx) != count:
            raise ValueError("A repeated request gives a different token total: counts unreliable.")
        totals[pack["alert"]["tx_index"]] = count
    values = list(totals.values())
    return {
        "model": model,
        "measured_with_context": num_ctx,
        "packs": len(files),
        "prompt_overhead_tokens": overhead,
        "prompt_tokens_per_pack": spread(values),
        "pack_only_tokens": spread([v - overhead for v in values]),
        "per_alert": {str(k): v for k, v in sorted(totals.items())},
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--packs-dir", default=PACKS_DIR)
    parser.add_argument("--out", default=TOKENS_PATH)
    parser.add_argument("--model", default=MODEL_TAG)
    args = parser.parse_args(argv)
    result = measure(args.packs_dir, model=args.model)
    write_json(args.out, result)
    for key in ("model", "packs", "prompt_overhead_tokens"):
        print(f"{key}: {result[key]}")
    for key in ("prompt_tokens_per_pack", "pack_only_tokens"):
        print(f"{key}: {result[key]}")
    print(f"Written: {args.out}")


if __name__ == "__main__":
    main()
