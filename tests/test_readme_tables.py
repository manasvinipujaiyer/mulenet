"""The README's results must match the committed report."""

import json
from pathlib import Path

import pytest

from mulenet import readme_tables as rt

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def results() -> dict:
    return json.loads((ROOT / rt.RESULTS).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def readme() -> str:
    return (ROOT / rt.README).read_text(encoding="utf-8")


def test_readme_tables_match_the_report(results, readme):
    assert rt.update(readme, rt.render(results)) == readme


def test_every_block_is_generated(results, readme):
    names = [m[2] for m in rt.BLOCK.finditer(readme)]
    assert sorted(names) == sorted(rt.render(results))


def test_headline_numbers_are_in_the_readme(results, readme):
    head = results["models"]["headline"]
    assert f"**{head['classification']['f1']:.3f}**" in readme
    low, high = head["bootstrap_f1_ci95"]
    assert f"{low:.4f} to {high:.4f}" in readme
    assert f"{head['seed_f1']['mean']:.4f} ± {head['seed_f1']['sd']:.4f}" in readme


def test_a_changed_number_is_caught(results, readme):
    changed = json.loads(json.dumps(results))
    changed["models"]["headline"]["classification"]["f1"] = 0.5
    assert rt.update(readme, rt.render(changed)) != readme


def test_update_refuses_missing_or_extra_blocks(results, readme):
    with pytest.raises(ValueError):
        rt.update("no blocks here", rt.render(results))
    with pytest.raises(ValueError):
        rt.update(
            readme.replace("results:begin pooled_note", "results:begin other"), rt.render(results)
        )


def test_paper_figures_match_the_baselines_document():
    baselines = (ROOT / "docs/baselines.md").read_text(encoding="utf-8")
    for name, value in rt.PAPER:
        assert f"| {name} | {value} |" in baselines


def test_minutes_and_labels():
    assert rt.minutes(3423.0) == "3,423"
    assert rt.minutes(12.5) == "12.5"
    assert rt.minutes("none") == "none"
    assert rt.f4(0.17958) == "0.1796"


def test_random_baselines_are_computed_from_the_counts(results):
    blocks = rt.render(results)
    assert blocks["alerts_baseline"] == (
        "For comparison, 100 randomly chosen transactions would hold on average 0.08 "
        "laundering transactions on 9 September (514 of 654,467) and 0.21 on 10 September "
        "(442 of 208,325).\n"
    )
    assert blocks["mule_baseline"] == (
        "At most 3,222 accounts (two per laundering transaction, 1,611 × 2) touch a laundering "
        "transaction, so at most 1.5% of the 215,415 sender accounts are true mules; "
        "100 randomly chosen sender accounts would hold on average at most about 1.5. "
        "This is an upper bound from counts.\n"
    )
