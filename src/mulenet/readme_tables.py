"""Write the README's test results from ``reports/test_results.json``.

Every number between a pair of ``<!-- results:begin NAME -->`` and ``<!-- results:end NAME -->``
markers in the README is generated here from the committed report, so the README cannot drift
from it. Nothing is computed beyond rounding, the shares named in the text and simple
arithmetic on committed counts: the expected laundering among 100 random transactions, and an
upper bound on true mules (two accounts per laundering transaction) scaled to 100 accounts.

Run from the repository root: ``uv run python -m mulenet.readme_tables`` rewrites the blocks,
and ``--check`` only reports whether they are up to date.
"""

import argparse
import json
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

README = "README.md"
RESULTS = "reports/test_results.json"
BLOCK = re.compile(r"(<!-- results:begin (\w+) -->\n)(.*?)(<!-- results:end \2 -->)", re.S)

# The published figures, as printed (docs/baselines.md, NeurIPS 2023 proceedings, Table 2).
PAPER = (("GFP + LightGBM", "62.86 ± 0.25"), ("GFP + XGBoost", "63.23 ± 0.17"))
MODEL_ORDER = ("headline", "second")


def f4(value: float) -> str:
    return f"{value:.4f}"


def count(value: int) -> str:
    return f"{value:,}"


def minutes(value) -> str:
    """Exact minutes, with no rounding beyond dropping a trailing ``.0``."""
    if isinstance(value, str):
        return value
    return f"{value:,.0f}" if value == int(value) else f"{value:,.1f}"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def model_label(name: str, model: dict) -> str:
    """``Headline (2–8 September)``, from the model's own training window."""
    first = datetime.fromisoformat(model["training_rows"]["from"])
    last = datetime.fromisoformat(model["training_rows"]["before"]) - timedelta(days=1)
    label = f"{name.capitalize()} ({first.day}–{last.day} September)"
    return f"**{label}**" if name == MODEL_ORDER[0] else label


def day_label(key: str) -> str:
    return f"{datetime.fromisoformat(key).day} September"


def render(results: dict) -> dict[str, str]:
    """Every generated block, by name."""
    models = {name: results["models"][name] for name in MODEL_ORDER}
    head, second = models["headline"], models["second"]
    classification = {name: m["classification"] for name, m in models.items()}
    out: dict[str, str] = {}

    def spread(model: dict) -> str:
        seeds = model["seed_f1"]
        return f"{f4(seeds['mean'])} ± {f4(seeds['sd'])}"

    def interval(model: dict) -> str:
        low, high = model["bootstrap_f1_ci95"]
        return f"{f4(low)} to {f4(high)}"

    out["headline_sentence"] = (
        f"On the test period ({count(results['transactions'])} transactions, "
        f"{count(results['laundering'])} of them laundering), the headline model's "
        f"minority-class F1 is **{classification['headline']['f1']:.3f}** (seed 0; "
        f"{f4(classification['headline']['f1'])}). Its bootstrap 95% interval is "
        f"{interval(head)}, and over seeds 0 to 4 its mean is {spread(head)} (sample standard "
        f"deviation). The second model's F1 is {classification['second']['f1']:.3f} "
        f"({f4(classification['second']['f1'])}), with interval {interval(second)} and seed mean "
        f"{spread(second)}.\n"
    )

    rows = []
    for name, model in models.items():
        c = classification[name]
        rows.append(
            [
                model_label(name, model),
                count(model["training_rows"]["rows"]),
                f4(model["threshold"]),
                count(c["flagged"]),
                f"{count(c['tp'])} / {count(c['fp'])} / {count(c['fn'])}",
                f4(c["precision"]),
                f4(c["recall"]),
                f4(c["f1"]),
                interval(model),
                spread(model),
            ]
        )
    out["results_table"] = table(
        [
            "Model",
            "Training rows",
            "Threshold",
            "Flagged",
            "TP / FP / FN",
            "Precision",
            "Recall",
            "F1 (seed 0)",
            "Bootstrap 95% interval",
            "Seeds 0-4, mean ± sd",
        ],
        rows,
    )

    rows = [[name, value] for name, value in PAPER]
    for name, model in models.items():
        label = model_label(name, model)
        rows.append([f"MuleNet {label}, seed 0", f"{classification[name]['f1'] * 100:.2f}"])
        seeds = model["seed_f1"]
        rows.append(
            [f"MuleNet {label}, seeds 0-4", f"{seeds['mean'] * 100:.2f} ± {seeds['sd'] * 100:.2f}"]
        )
    out["comparison_table"] = table(["Model", "F1 (%)"], rows)

    rows = []
    for key in head["alerts"]:
        if key.startswith("later"):
            continue
        for name, model in models.items():
            a = model["alerts"][key]
            rows.append(
                [
                    day_label(key) if name == MODEL_ORDER[0] else "",
                    count(a["laundering"]) if name == MODEL_ORDER[0] else "",
                    model_label(name, model),
                    count(a["caught"]),
                    f4(a["precision"]),
                    f4(a["recall"]),
                ]
            )
    out["alerts_table"] = table(
        ["Day", "Laundering that day", "Model", "Caught in 100 alerts", "Precision", "Recall"],
        rows,
    )

    # Arithmetic on counts already in the committed report. No new run, no new data read.
    days = [key for key in head["alerts"] if not key.startswith("later")]
    parts = []
    for number, key in enumerate(days):
        a = head["alerts"][key]
        expected = a["alerts"] * a["laundering"] / a["transactions"]
        noun = " laundering transactions" if number == 0 else ""
        parts.append(
            f"{expected:.2f}{noun} on {day_label(key)} "
            f"({count(a['laundering'])} of {count(a['transactions'])})"
        )
    out["alerts_baseline"] = (
        f"For comparison, {head['alerts'][days[0]]['alerts']} randomly chosen transactions would "
        f"hold on average {' and '.join(parts)}.\n"
    )

    pooled = head["alerts"]["later dates"]
    pooled_second = second["alerts"]["later dates"]
    share = pooled["laundering"] / pooled["transactions"]
    out["pooled_note"] = (
        f"The pooled later dates ({count(pooled['transactions'])} transactions in all) have one "
        f"budget of 100 alerts, reported apart from the two days. Their alert precision "
        f"({pooled['precision']:.2f} for the headline model, {pooled_second['precision']:.2f} for "
        f"the second) reflects their makeup, not model skill: {count(pooled['laundering'])} of "
        f"those {count(pooled['transactions'])} transactions are laundering ({share:.1%}), "
        f"against {results['laundering'] / results['transactions']:.2%} of all test "
        f"transactions.\n"
    )

    out["mule_table"] = table(
        ["Model", "Sender accounts ranked", "True mules in the top 100", "Precision"],
        [
            [
                model_label(name, model),
                count(model["mule_ranking"]["sender_accounts"]),
                count(model["mule_ranking"]["true_mules"]),
                f"{model['mule_ranking']['precision']:.2f}",
            ]
            for name, model in models.items()
        ],
    )

    ranking = head["mule_ranking"]
    # Each laundering transaction has one sender and one receiver, so it touches at most two
    # accounts (one for a self-transfer). Arithmetic on committed counts only.
    touching = 2 * results["laundering"]
    upper = touching / ranking["sender_accounts"]
    out["mule_baseline"] = (
        f"At most {count(touching)} accounts (two per laundering transaction, "
        f"{count(results['laundering'])} × 2) touch a laundering transaction, so at most "
        f"{upper:.1%} of the {count(ranking['sender_accounts'])} sender accounts are true mules; "
        f"{ranking['ranked']} randomly chosen sender accounts would hold on average at most about "
        f"{ranking['ranked'] * upper:.1f}. This is an upper bound from counts.\n"
    )

    rows = []
    crossing = head["time_to_detection"]["primary"]["crossing_attempts"]
    attempts = head["time_to_detection"]["primary"]["with_crossing"]["attempts"]
    for name, model in models.items():
        for version, version_label in (("primary", "primary"), ("strict_minute", "strict-minute")):
            ttd = model["time_to_detection"][version]
            for key, crossing_label in (("with_crossing", "with"), ("without_crossing", "without")):
                part = ttd[key]
                rows.append(
                    [
                        model_label(name, model),
                        version_label,
                        crossing_label,
                        count(part["attempts"]),
                        f"{count(part['never_flagged'])} ({f4(part['never_flagged_rate'])})",
                        minutes(part["median_minutes"]),
                    ]
                )
    out["ttd_table"] = table(
        [
            "Model",
            "Version",
            "Crossing attempts",
            "Attempts",
            "Never flagged (rate)",
            "Median minutes to detection (flagged attempts)",
        ],
        rows,
    )
    out["ttd_note"] = (
        f"For {count(crossing)} of the {count(attempts)} attempts the clock starts before 9 "
        f"September; their earlier rows are included, and nothing is cut off. "
        f'"Without" leaves those attempts out.\n'
    )

    patterns = head["pattern_recall"]["by_pattern"]
    rows = []
    for pattern, part in patterns.items():
        other = second["pattern_recall"]["by_pattern"][pattern]
        rows.append(
            [
                pattern,
                count(part["transactions"]),
                f"{count(part['flagged'])} ({f4(part['recall'])})",
                f"{count(other['flagged'])} ({f4(other['recall'])})",
            ]
        )
    out["pattern_table"] = table(
        [
            "Pattern",
            "Laundering transactions",
            "Headline: flagged (recall)",
            "Second: flagged (recall)",
        ],
        rows,
    )

    none, none_second = patterns["no pattern"], second["pattern_recall"]["by_pattern"]["no pattern"]
    out["no_pattern_note"] = (
        f"Laundering in no listed pattern was almost never caught: "
        f"{count(none['flagged'])} of {count(none['transactions'])} transactions by the headline "
        f"model and {count(none_second['flagged'])} of {count(none_second['transactions'])} by "
        f"the second.\n"
    )

    run = results["run"]
    out["run_facts"] = (
        f"The run took {run['total_seconds']:.2f} s and peaked at {run['peak_memory_mb']:,.1f} "
        f"MiB of memory"
        + (
            ", above the 3 GB report threshold.\n"
            if run["above_report_threshold"]
            else ", under the 3 GB report threshold and the 4,096 MiB limit.\n"
            if not run["above_limit"]
            else ", above the 4,096 MiB limit.\n"
        )
    )
    return out


def update(text: str, blocks: dict[str, str]) -> str:
    """The README text with every marked block replaced by its generated version."""
    names = [m[2] for m in BLOCK.finditer(text)]
    if set(names) != set(blocks) or len(names) != len(set(names)):
        raise ValueError(f"The README blocks {sorted(names)} differ from {sorted(blocks)}.")
    return BLOCK.sub(lambda m: m[1] + blocks[m[2]] + m[4], text)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="only check that it is up to date")
    args = parser.parse_args(argv)
    results = json.loads(Path(RESULTS).read_text(encoding="utf-8"))
    text = Path(README).read_text(encoding="utf-8")
    new = update(text, render(results))
    if args.check:
        if new != text:
            print("The README results are out of date.", file=sys.stderr)
            raise SystemExit(1)
        print("The README results are up to date.")
        return
    Path(README).write_text(new, encoding="utf-8")
    print(f"Written: {README}")


if __name__ == "__main__":
    main()
