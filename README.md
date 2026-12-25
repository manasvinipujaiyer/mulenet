# MuleNet

This repository is one project in two parts, both on IBM's synthetic anti-money-laundering data.
**MuleNet** scores transactions with transparent network features and LightGBM, and was tested on
the test period once, under a pre-registration. **AlertPilot** has a local LLM draft cited
summaries of MuleNet's alerts, a code checker test the claims against the data, and a retry and a
filter act on the checker's verdicts.

- [Part 1: MuleNet](#part-1-mulenet)
- [Part 2: AlertPilot](#part-2-alertpilot)
- [Limits](#limits) and [AlertPilot limits](#alertpilot-limits)
- [How to reproduce](#how-to-reproduce)

## Part 1: MuleNet

MuleNet is a set of transparent, time-respecting network features, scored with LightGBM on IBM's
synthetic HI-Small anti-money-laundering data. It is judged with investigator measures (alerts
per day, mule ranking, time to detection, recall by laundering pattern), and its models were
pre-registered and scored on the test period once.

**Status:** v1 is complete. The pre-registered test run was made once, in one attempt, with no
crash and no corrected run ([run log](docs/preregistration.md#run-log)). MuleNet's F1 is far
below the published figures. It claims no new method and no improvement.

### Headline result

<!-- results:begin headline_sentence -->
On the test period (863,900 transactions, 1,611 of them laundering), the headline model's minority-class F1 is **0.180** (seed 0; 0.1796). Its bootstrap 95% interval is 0.1579 to 0.1993, and over seeds 0 to 4 its mean is 0.1748 ± 0.0045 (sample standard deviation). The second model's F1 is 0.165 (0.1647), with interval 0.1445 to 0.1840 and seed mean 0.1643 ± 0.0096.
<!-- results:end headline_sentence -->

The models, features, threshold rule and measures were written down in the
[pre-registration](docs/preregistration.md) before the test period was opened, and the test
period was scored once. Both models are reported whatever they show. Every results figure in the
generated blocks of this part is generated from [reports/test_results.json](reports/test_results.json) by
`mulenet.readme_tables`, and a test checks that these generated blocks match it. The prose
around them is not checked by the test.

<!-- results:begin results_table -->
| Model | Training rows | Threshold | Flagged | TP / FP / FN | Precision | Recall | F1 (seed 0) | Bootstrap 95% interval | Seeds 0-4, mean ± sd |
|---|---|---|---|---|---|---|---|---|---|
| **Headline (2–8 September)** | 3,099,524 | 0.1008 | 828 | 219 / 609 / 1,392 | 0.2645 | 0.1359 | 0.1796 | 0.1579 to 0.1993 | 0.1748 ± 0.0045 |
| Second (2–6 September) | 2,134,000 | 0.0976 | 1,000 | 215 / 785 / 1,396 | 0.2150 | 0.1335 | 0.1647 | 0.1445 to 0.1840 | 0.1643 ± 0.0096 |
<!-- results:end results_table -->

<!-- results:begin run_facts -->
The run took 277.77 s and peaked at 1,713.9 MiB of memory, under the 3 GB report threshold and the 4,096 MiB limit.
<!-- results:end run_facts -->

The headline model is fitted on 2–8 September, the second on 2–6 September (the paper's
training days, except that 1 September is left out). F1 here is the minority-class (laundering)
F1 over transactions at the threshold that maximises F1 on each model's own fitting rows. The
bootstrap interval resamples transactions and is too narrow (see [Limits](#limits)).

### Comparison with the paper

The closest published method is graph features with LightGBM on the same dataset: GFP + LightGBM
62.86 ± 0.25 and GFP + XGBoost 63.23 ± 0.17 (HI-Small, minority-class F1 in percent, Table 2 of
the NeurIPS 2023 proceedings; see [docs/baselines.md](docs/baselines.md)). These figures were
read from the paper's PDF by an AI tool and have not been checked by hand.

<!-- results:begin comparison_table -->
| Model | F1 (%) |
|---|---|
| GFP + LightGBM | 62.86 ± 0.25 |
| GFP + XGBoost | 63.23 ± 0.17 |
| MuleNet **Headline (2–8 September)**, seed 0 | 17.96 |
| MuleNet **Headline (2–8 September)**, seeds 0-4 | 17.48 ± 0.45 |
| MuleNet Second (2–6 September), seed 0 | 16.47 |
| MuleNet Second (2–6 September), seeds 0-4 | 16.43 ± 0.96 |
<!-- results:end comparison_table -->

MuleNet is far below the published figures, as the table shows. This project does not explain
the gap. These are the differences, all of them recorded before the run:

- **Features:** seven simple, named features (fan-in and fan-out over 1 and 7 days, minutes since
  the last inflow, an outflow share, a self-transfer flag) against the graph features of the
  paper's Graph Feature Preprocessor (GFP), which MuleNet does not implement. See
  [docs/features.md](docs/features.md).
- **History:** stricter. A row uses only transactions at or before its own time. The reference
  GNN graphs hold every edge up to the end of the split's period, later edges included.
- **Split code:** MuleNet reimplements the rule in the authors' GNN code. Whether the published
  GFP results used the same split code or history has not been confirmed.
- **Model settings and threshold rule:** MuleNet's own. The threshold is chosen on the rows the
  model was fitted on.
- **Day-0 exclusion:** 1 September is not used as training rows by either model (it looks like a
  start-up effect), though later rows use it as history.
- **Training period:** the headline model also trains on the validation days (7–8 September);
  the second model uses the paper's training period apart from 1 September.
- **The ±:** the paper does not define it and appears to use 4 seeds. MuleNet uses seeds 0 to 4
  and the sample standard deviation.

**What is reproduced and what is new.** The temporal split rule (the authors' Multi-GNN code's rule) and the metric follow the
paper's. The published results themselves are not reproduced: MuleNet is a different, simpler
pipeline and scores far lower. New here are the investigator measures and the results by
laundering pattern; the paper reports no results by pattern ([docs/baselines.md](docs/baselines.md)).

### Investigator measures

All measures use the same frozen models and are in
[reports/test_results.json](reports/test_results.json). The definitions are in the
[evaluation plan](docs/evaluation_plan.md) and the pre-registration; the 100-alert budget is an
assumption, not an industry standard.

#### 100 alerts per day

The 100 highest-scoring transactions of each day are the alerts, whether or not they reach the F1
threshold.

<!-- results:begin alerts_table -->
| Day | Laundering that day | Model | Caught in 100 alerts | Precision | Recall |
|---|---|---|---|---|---|
| 9 September | 514 | **Headline (2–8 September)** | 47 | 0.4700 | 0.0914 |
|  |  | Second (2–6 September) | 30 | 0.3000 | 0.0584 |
| 10 September | 442 | **Headline (2–8 September)** | 40 | 0.4000 | 0.0905 |
|  |  | Second (2–6 September) | 35 | 0.3500 | 0.0792 |
<!-- results:end alerts_table -->

<!-- results:begin alerts_baseline -->
For comparison, 100 randomly chosen transactions would hold on average 0.08 laundering transactions on 9 September (514 of 654,467) and 0.21 on 10 September (442 of 208,325).
<!-- results:end alerts_baseline -->

<!-- results:begin pooled_note -->
The pooled later dates (1,108 transactions in all) have one budget of 100 alerts, reported apart from the two days. Their alert precision (0.99 for the headline model, 1.00 for the second) reflects their makeup, not model skill: 655 of those 1,108 transactions are laundering (59.1%), against 0.19% of all test transactions.
<!-- results:end pooled_note -->

#### Mule account ranking

Each account is ranked by its highest transaction score as sender; a true mule sent or received
at least one laundering transaction in the period.

<!-- results:begin mule_table -->
| Model | Sender accounts ranked | True mules in the top 100 | Precision |
|---|---|---|---|
| **Headline (2–8 September)** | 215,415 | 82 | 0.82 |
| Second (2–6 September) | 215,415 | 77 | 0.77 |
<!-- results:end mule_table -->

<!-- results:begin mule_baseline -->
At most 3,222 accounts (two per laundering transaction, 1,611 × 2) touch a laundering transaction, so at most 1.5% of the 215,415 sender accounts are true mules; 100 randomly chosen sender accounts would hold on average at most about 1.5. This is an upper bound from counts.
<!-- results:end mule_baseline -->

#### Time to detection

Minutes from the timestamp of an attempt's earliest matched transaction to its first flagged
transaction in the test period (clarification 6 of the pre-registration). The strict-minute version recomputes the features with only strictly earlier
minutes and refits the model; it is a sensitivity check, not a bound.

<!-- results:begin ttd_table -->
| Model | Version | Crossing attempts | Attempts | Never flagged (rate) | Median minutes to detection (flagged attempts) |
|---|---|---|---|---|---|
| **Headline (2–8 September)** | primary | with | 183 | 102 (0.5574) | 3,423 |
| **Headline (2–8 September)** | primary | without | 86 | 54 (0.6279) | 1,320 |
| **Headline (2–8 September)** | strict-minute | with | 183 | 98 (0.5355) | 3,024 |
| **Headline (2–8 September)** | strict-minute | without | 86 | 52 (0.6047) | 941 |
| Second (2–6 September) | primary | with | 183 | 103 (0.5628) | 3,032 |
| Second (2–6 September) | primary | without | 86 | 54 (0.6279) | 941 |
| Second (2–6 September) | strict-minute | with | 183 | 100 (0.5464) | 3,198 |
| Second (2–6 September) | strict-minute | without | 86 | 51 (0.5930) | 1,638 |
<!-- results:end ttd_table -->

<!-- results:begin ttd_note -->
For 97 of the 183 attempts the clock starts before 9 September; their earlier rows are included, and nothing is cut off. "Without" leaves those attempts out.
<!-- results:end ttd_note -->

The median is over flagged attempts only; the rate column counts the attempts never flagged.

#### Recall by laundering pattern

<!-- results:begin pattern_table -->
| Pattern | Laundering transactions | Headline: flagged (recall) | Second: flagged (recall) |
|---|---|---|---|
| BIPARTITE | 66 | 6 (0.0909) | 8 (0.1212) |
| CYCLE | 99 | 11 (0.1111) | 5 (0.0505) |
| FAN-IN | 123 | 40 (0.3252) | 48 (0.3902) |
| FAN-OUT | 131 | 15 (0.1145) | 15 (0.1145) |
| GATHER-SCATTER | 381 | 81 (0.2126) | 81 (0.2126) |
| RANDOM | 84 | 22 (0.2619) | 16 (0.1905) |
| SCATTER-GATHER | 239 | 26 (0.1088) | 27 (0.1130) |
| STACK | 117 | 17 (0.1453) | 14 (0.1197) |
| no pattern | 371 | 1 (0.0027) | 1 (0.0027) |
<!-- results:end pattern_table -->

<!-- results:begin no_pattern_note -->
Laundering in no listed pattern was almost never caught: 1 of 371 transactions by the headline model and 1 of 371 by the second.
<!-- results:end no_pattern_note -->

### Limits

The full list, with links, is in [docs/limits.md](docs/limits.md). The main ones:

- **Synthetic data only.** Nothing here says how MuleNet would behave on real transactions.
- **Validation was reused** for several decisions (which features to keep, whether to leave out
  1 September), so validation F1 is optimistic. The test period was not used for any decision.
- **One test run.** One split, one fit per seed, one attempt.
- **Strict-minute is a sensitivity check,** not a guaranteed bound.
- **The bootstrap intervals are too narrow:** they treat transactions as independent, though many
  belong to one laundering attempt, and they ignore fit-to-fit variation.
- **Baseline figures were read by an AI tool** from the paper's PDF twice and cross-checked
  against arXiv v3. Nobody has checked them by hand.
- **Pooled later dates:** their alert precision reflects the dates' makeup, not model skill.
- **Pre-opening reads of the test period** (pre-registration, clarification 38): conversion read
  and wrote every raw row and checked labels; the one-time per-split label count was made with the
  flag set; the Week 9 descriptive statistics covered all days without labels; later code scans the
  whole file lazily, and whether it touched test row groups was not verified; the pattern read
  parsed and dropped rows at or after the test period. No test label or pattern row was knowingly
  used, and none was used to choose a model, feature or measure.
- **Run log:** one attempt, no crash, no re-run, no corrected run, and no departure from the
  pre-registration found.

## Part 2: AlertPilot

AlertPilot builds an evidence pack for each alert by code (the transaction, the two accounts and
the rows around them), and a 3.8B local model (`phi4-mini`) drafts claims and a summary that cite
it. A code checker marks each claim supported, unsupported or uncheckable. The versions compared
are v2, v3 (stricter, structured claims), v3 with one retry on the claims not supported, and that
output after a filter that keeps only supported claims and the sentences citing them.
Full account: [docs/alertpilot.md](docs/alertpilot.md) and the
[Week 19 pre-registration](docs/alertpilot_prereg.md).

### Results

Week 19 is 200 alerts of the test period (the top 100 of 9 and of 10 September), pre-registered
and run once, with one interruption and resume. Week 18, in brackets, is 200 validation alerts
ranked 101-200 of each day. The two differ in period, ranks and share of laundering, and no test of
the differences was made. From [week19_batch.json](reports/week19_batch.json) and
[week18_results.json](reports/week18_results.json).

<!-- results:begin alertpilot_table -->
| Week 19 (Week 18) | v2 | v3 | v3 + retry | v3 + retry, filtered |
|---|---|---|---|---|
| Format failures, of 200 drafts | 9 (14) | 49 (28) | 49 (28) | — |
| Claims | 1,058 (973) | 915 (962) | 834 (848) | 645 (705) |
| Unsupported, of checkable claims | 37.3% (36.6%) | 33.9% (28.7%) | 21.4% (16.5%) | 0.0% (0.0%) |
| Uncheckable claims | 26.8% (17.3%) | 2.6% (2.2%) | 1.6% (0.5%) | 0.0% (0.0%) |
| Valid drafts with an unsupported claim | 75.4% (76.9%) | 88.1% (79.7%) | 58.9% (43.0%) | 0 (0) |
| Sentences kept | — | — | — | 60.2% (67.1%) |
| Empty summaries | — | — | — | 6.0% (7.0%) |
<!-- results:end alertpilot_table -->

A share "of checkable" leaves out uncheckable claims. In the filtered column, "Claims" is the
number the filter keeps. The filtered column's zeros follow from how
the filter works, and are not an independent check of the claims.

<!-- results:begin alertpilot_finding -->
**Main finding.** On the test-period alerts, 37.3% of v2's checkable claims were unsupported, 33.9% of v3's, and 21.4% after v3's one retry. The filter shows none of the claims the checker marks unsupported, and keeps 60.2% of sentences.
<!-- results:end alertpilot_finding -->

The sentences that survive are not checked for wording. No person has checked the checker: the
[audits](docs/alertpilot.md#audit) were by an AI reader.

### What did not work

**Pattern names** (Week 19):

<!-- results:begin alertpilot_patterns -->
| Answer | Laundering alerts named correctly (of 87) | False pattern on other alerts (of 113) |
|---|---|---|
| v2 | 17/87 | 101/113 |
| v3 | 10/87 | 90/113 |
| v3 + retry | 10/87 | 88/113 |
| Always FAN-IN | 14/87 | 100% |
| Always GATHER-SCATTER (chosen with the key) | 22/87 | 100% |
| Always "no clear pattern" | 0/87 | 0% |
<!-- results:end alertpilot_patterns -->

Every version named fewer laundering patterns correctly than always answering the most common one,
and v3, with or without the retry, also fewer than always answering FAN-IN. v2 named a few more
than always FAN-IN. All versions claimed a pattern for most alerts that have none. This gives no
sign that the model reads the pattern from the pack.

<!-- results:begin alertpilot_negatives -->
- **Cut-off replies:** 49 of 200 v3 drafts hit the output cap (28 of 200 in Week 18).
- **Unsupported claims remain:** 58.9% of valid v3 + retry drafts (89/151) still hold at least one before filtering.
<!-- results:end alertpilot_negatives -->
- **Worse than Week 18:** v3 + retry had more unsupported and uncheckable claims on the
  test-period alerts, and more cut-off replies.

### AlertPilot limits

The full list is in [docs/limits.md](docs/limits.md#alertpilot).

- **Synthetic data only,** as for MuleNet.
- **One small model:** `phi4-mini`, 3.8B, run locally. Nothing here speaks for larger models.
- **The checker grades its own retry and filter:** the retry is told the checker's verdicts, the
  filter applies them, and the same checker measures the result.
- **No person has checked the checker.** Its audits were by an AI reader.
- **Counts include rows after the alert,** so these are not summaries a system could have written
  at alert time.
- **Week 19 read the test period again,** after MuleNet's one test run: features and scores to
  rank alerts and build packs, and labels and patterns for the answer key. It was pre-registered,
  and MuleNet's results are unchanged.
- **The Week 19 run was interrupted** and finished with `--resume`; the cause was not recorded, and
  its run time and memory figures cover the resumed part only.
- **Other Week 19 departures and gaps** are listed under
  [deviations](docs/alertpilot.md#deviations-and-interruption): among them, what else was open
  after the restart was not recorded, and the pack-builder check has no committed report.
- **Timings were taken on an 8 GB machine, some under memory pressure**
  ([Week 16](docs/alertpilot.md#week-16-drafts-with-a-local-model)); they are not the model's speed.

## What I'd do next

- **Richer graph features,** such as short cycles and 2-hop counts, which v1 does not build
  ([docs/model.md](docs/model.md)).
- **LI-Small and the alert-budget objective for v2:** train for a fixed daily alert budget and
  evaluate on LI-Small, which v1 never touches.
- **Catching laundering outside the listed patterns:** almost none of it was caught here, and
  close to half of the laundering transactions in train and validation are in no listed pattern.
- **AlertPilot: a person auditing the checker,** including claims it rejects.
- **A larger model,** with the same packs and checker.
- **Packs that reach further,** for patterns of several steps: most development packs showed only
  part of the laundering attempt.
- **A higher output cap for structured claims,** tested on a fresh set of alerts.

## What MuleNet is not

- It is not a new method and does not claim to beat published results.
- It is not a production monitoring system. The data is synthetic.
- v1 never downloads, loads or reads LI-Small, which is reserved for v2.

## Data, licence and credit

The data is IBM's synthetic dataset,
[IBM Transactions for Anti Money Laundering (AML)](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml/),
released under the
[Community Data License Agreement – Sharing – Version 1.0](https://cdla.dev/sharing-1-0/)
(CDLA-Sharing-1.0). No data files are included in this repository, only file
hashes, aggregate statistics and code.

It is described in:

> E. Altman, J. Blanuša, L. von Niederhäusern, B. Egressy, A. Anghel and
> K. Atasu. "Realistic Synthetic Financial Transactions for Anti-Money
> Laundering Models." NeurIPS 2023, Datasets and Benchmarks Track.
> [arXiv:2306.16424](https://arxiv.org/abs/2306.16424)

The temporal split reimplements the rule in IBM's
[Multi-GNN](https://github.com/IBM/Multi-GNN) repository (Apache-2.0).

## How to reproduce

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.12 if needed, and LightGBM needs
`libomp` on macOS.

1. **Set up and check** (the tests use small made-up files and need no data):

   ```bash
   uv sync
   uv run ruff check .
   uv run pytest
   ```

2. **Download** `HI-Small_Trans.csv` and `HI-Small_Patterns.txt` from the Kaggle page into
   `data/raw/`. Do not download any `LI-` file. Check that the hashes match
   [data_sources.json](data_sources.json):

   ```bash
   shasum -a 256 data/raw/HI-Small_Trans.csv data/raw/HI-Small_Patterns.txt
   ```

   The expected SHA-256 values are `b19d39f515523373f991b689c07e11e7b0b95c17a2c27a87d91584ae16c5b040`
   for the transactions and `2c546b5ce6009e73851f0139af053cf845f08bf92f3bc82fe1eb937dec2ef39b`
   for the patterns.

3. **Build the data and features**, from the repository root, in order:

   ```bash
   uv run python -m mulenet.convert
   uv run python -m mulenet.eda
   uv run python -m mulenet.patterns
   uv run python -m mulenet.features
   ```

   These commands also rewrite the committed `week9_*` and `week10_features.json` reports.
   The split is already committed in [splits/split_v1.json](splits/split_v1.json). Recomputing it
   (`mulenet.split`) counts test labels and needs `MULENET_OPEN_TEST=1`; it is not needed.

4. **Development runs** (train and validation only; each rewrites its report in `reports/`):

   ```bash
   uv run python -m mulenet.model
   uv run python -m mulenet.diagnostics
   uv run python -m mulenet.strict_minute
   uv run python -m mulenet.questions
   uv run python -m mulenet.candidates
   ```

5. **Dry run** of the test-run code on validation with the second model. It rewrites
   `reports/week13_dryrun.json`, shows the code runs, and no decision is taken from it:

   ```bash
   uv run python -m mulenet.testrun --dry-run
   ```

6. **The test run.** It needs `MULENET_OPEN_TEST=1`, a clean working tree and the code commit
   recorded in the pre-registration, and it is meant to run once. It writes
   [reports/test_results.json](reports/test_results.json) once and refuses to overwrite it. It
   has already been run, so a new run is not part of reproducing the committed results:

   ```bash
   MULENET_OPEN_TEST=1 uv run python -m mulenet.testrun
   ```

   Set the flag for that one command only. The rules for crashes and corrected runs are in the
   [pre-registration](docs/preregistration.md).

7. **README results.** Rewrite the generated tables from the committed reports, or check them:

   ```bash
   uv run python -m mulenet.readme_tables
   uv run python -m mulenet.readme_tables --check
   ```

Peak memory was 1,713.9 MiB for the test run, and no more than 1,521.3 MiB for the other runs
recorded in `reports/` ([week10_features.json](reports/week10_features.json),
[week11_ablation.json](reports/week11_ablation.json),
[week11_diagnostics.json](reports/week11_diagnostics.json),
[week12_strict_minute.json](reports/week12_strict_minute.json),
[week12_questions.json](reports/week12_questions.json),
[week12_candidates.json](reports/week12_candidates.json),
[week13_dryrun.json](reports/week13_dryrun.json)).

Load a split in Python:

```python
from mulenet.data import load_split

train = load_split("train")  # a Polars LazyFrame
validation = load_split("validation")
```

`load_split("test")` is refused unless `MULENET_OPEN_TEST=1` is set.

### Reproducing AlertPilot

Do the MuleNet steps 1 to 3 first. Then install [Ollama](https://ollama.com) (the runs used
0.40.25) and get the model:

```bash
ollama pull phi4-mini
```

Start the server in its own terminal, with no other Ollama running, and leave it open:

```bash
OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve
```

Check that the digest of `phi4-mini:latest` in `curl -s http://127.0.0.1:11434/api/tags` is
`78fad5d182a7c33065e153a5f8ba210754207ba9d91973f57dffa7f487363753`. The tag can move; the Week 19
batch refuses any other digest.

**Use a separate clone, and run the commands in this order** from the repository root. They
rewrite committed reports:

| Command | Rewrites in `reports/` |
|---|---|
| `packs`, `answer_key` | `week15_packs.json`, `week15_answer_key.json` |
| `drafts`, `draft_score` | `week16_drafts.json`, `week16_drafts_v2.json`, `week16_scores.json` |
| `verify` | `week17_verify.json`, without its audit section |
| `fresh` | `week18_fresh_packs.json` |
| `results`, `fresh_score`, `draft_hashes` | `week18_results.json` |
| `batch_packs --split test`, `batch_measure` | `week19_packs.json`, `week19_batch.json` |

Run a second time, `fresh`, `batch_key`, `batch_packs` into a folder that holds packs, and
`improve --set fresh` or `batch` without `--resume` refuse. `packs`, `drafts` without `--resume`
and `improve --set dev` delete their earlier output first.

1. **Development packs and answer key** (Week 15):

   ```bash
   uv run python -m mulenet.alertpilot.packs
   uv run python -m mulenet.alertpilot.answer_key
   ```

2. **First drafts and scores** (Week 16):

   ```bash
   uv run python -m mulenet.alertpilot.drafts --model phi4-mini --prompt-version v1
   uv run python -m mulenet.alertpilot.drafts --model phi4-mini --prompt-version v2
   uv run python -m mulenet.alertpilot.draft_score
   ```

3. **Claim checker** (Week 17). `verify` rewrites its report without the audit; scoring an audit
   again needs marks, which are not in git.

   ```bash
   uv run python -m mulenet.alertpilot.verify
   uv run python -m mulenet.alertpilot.verify_audit --sample
   ```

4. **Retry and filter on fresh alerts** (Week 18). Do not run `improve --freeze`. The first
   command is an optional 5-pack check that gives no result.

   ```bash
   uv run python -m mulenet.alertpilot.improve --set dev
   uv run python -m mulenet.alertpilot.fresh
   uv run python -m mulenet.alertpilot.improve --set fresh
   uv run python -m mulenet.alertpilot.results --rescore
   uv run python -m mulenet.alertpilot.results
   uv run python -m mulenet.alertpilot.answer_key --packs-dir data/alertpilot/packs_fresh --key data/alertpilot/answer_key_fresh.json --report data/alertpilot/answer_key_fresh_counts.json
   uv run python -m mulenet.alertpilot.fresh_score
   uv run python -m mulenet.alertpilot.draft_hashes
   ```

5. **Test-period batch** (Week 19). This part needs
   `models/attempt-1/test_headline_seed0.txt`, the model file saved by MuleNet's one test run. It
   is not in git. A fresh clone can rebuild it with the v1 code after MuleNet steps 1 to 3. This
   fits the headline model (2-8 September, seed 0) on train and validation rows and refuses to
   replace an existing file. It asks for no test row; whether the file reader touched test row
   groups was not verified, as elsewhere ([limits](docs/limits.md)). Its peak memory was not
   recorded:

   ```bash
   uv run python - <<'PY'
   from pathlib import Path

   import polars as pl

   from mulenet.data import PARQUET_PATH, SPLIT_PATH, scan_history
   from mulenet.features import INPUT_COLUMNS
   from mulenet.testrun import fit, freeze, load_rows, training_windows, with_features

   history = scan_history("validation", PARQUET_PATH, SPLIT_PATH).select(INPUT_COLUMNS).collect()
   rows = load_rows("validation", PARQUET_PATH, SPLIT_PATH)
   table = with_features(rows, history, strict_minute=False)
   low, high = training_windows(SPLIT_PATH)["headline"]
   booster, _ = fit(table.filter((pl.col("timestamp") >= low) & (pl.col("timestamp") < high)), 0)
   print(freeze(booster, Path("models/attempt-1/test_headline_seed0.txt"), exclusive=True))
   PY
   ```

   The `sha256` it prints must be
   `e3912ba8b0256f84bc611c27b3e89f7bb9dfdd8f14262ebfc367ab2871976f5d`, the value in
   [test_results.json](reports/test_results.json). **If it differs, stop:** `batch_packs` will
   refuse the file. A refit with these calls reproduced the hash once, on 26 December, on the
   macOS arm64 machine the project was run on, with the versions in `uv.lock`. It may differ on
   another operating system, processor or library version; that was not tried.

   ```bash
   uv run python -m mulenet.alertpilot.batch_packs --split validation --compare data/alertpilot/packs_validation
   MULENET_OPEN_TEST=1 uv run python -m mulenet.alertpilot.batch_packs --split test
   MULENET_OPEN_TEST=1 uv run python -m mulenet.alertpilot.batch_key
   uv run python -m mulenet.alertpilot.batch
   uv run python -m mulenet.alertpilot.batch_measure
   uv run python -m mulenet.alertpilot.batch_audit --sample
   ```

   An interrupted `drafts`, `improve` or `batch` run is finished with `--resume`. After filling the
   sample's `my_mark` column, `batch_audit --score` adds the audit to the report.

**Kept outside git,** all under `data/` or `models/`:

| Folder or file | Contents |
|---|---|
| `data/raw/`, `data/features/` | The downloaded data and the built features |
| `data/alertpilot/packs_*/` | Evidence packs: development, fresh and test |
| `data/alertpilot/drafts_v1/`, `drafts_v2/`, `w18_*/`, `w19_batch/` | Drafts |
| `data/alertpilot/answer_key_*.json` | Answer keys |
| `data/alertpilot/*audit_sample.csv` | Audit samples and marks |
| `data/alertpilot/second_seed0_validation_refit.txt` | The second model, refitted by `packs` |
| `models/` | Saved MuleNet models |

The reports hold hashes of the Week 18 and Week 19 drafts and packs. A rerun need not give the
same drafts byte for byte.

## Reports and documents

| File | Contents |
|---|---|
| [data_sources.json](data_sources.json) | Data files, sizes, hashes, licence and citation |
| [reports/test_results.json](reports/test_results.json) | The one pre-registered test run: both models, every measure |
| [reports/week9_load.json](reports/week9_load.json) | Conversion: rows, types, account IDs, time and memory |
| [reports/week9_eda.json](reports/week9_eda.json) | Aggregate exploration; label statistics for train and validation only, plus full-data totals |
| [reports/week9_patterns.json](reports/week9_patterns.json) | Laundering patterns and matching, train and validation only |
| [reports/week10_features.json](reports/week10_features.json) | Features: rows, missing values, summaries, time and memory; no label statistics |
| [reports/week11_ablation.json](reports/week11_ablation.json) | LightGBM runs on the validation days, feature-group ablations with bootstrap intervals, kept features |
| [reports/week11_diagnostics.json](reports/week11_diagnostics.json) | Why train and validation differ in three feature quantities: by day and on matched history; no labels |
| [reports/week12_strict_minute.json](reports/week12_strict_minute.json) | The kept model on strict-minute features against the primary ones |
| [reports/week12_questions.json](reports/week12_questions.json) | Busy senders, 7-day effect by date, inflow-share gap and daily rows |
| [reports/week12_candidates.json](reports/week12_candidates.json) | Leaving 1 September out of the training rows |
| [reports/week13_dryrun.json](reports/week13_dryrun.json) | The test-run code run on validation with the second model, to show it runs; no decision is taken from it |
| [reports/week15_packs.json](reports/week15_packs.json), [week15_answer_key.json](reports/week15_answer_key.json) | AlertPilot: development packs and answer-key counts |
| [reports/week16_drafts.json](reports/week16_drafts.json), [week16_drafts_v2.json](reports/week16_drafts_v2.json), [week16_scores.json](reports/week16_scores.json) | First drafts (v1, v2) and pattern scores |
| [reports/week17_verify.json](reports/week17_verify.json) | The claim checker on v1 and v2, and its audit |
| [reports/week18_fresh_packs.json](reports/week18_fresh_packs.json), [week18_results.json](reports/week18_results.json) | Retry and filter on fresh validation alerts |
| [reports/week19_packs.json](reports/week19_packs.json), [week19_batch.json](reports/week19_batch.json) | The test-period batch |
| [docs/alertpilot.md](docs/alertpilot.md), [docs/alertpilot_prereg.md](docs/alertpilot_prereg.md) | AlertPilot's method, results and Week 19 pre-registration |
| [splits/split_v1.json](splits/split_v1.json) | Split boundaries, counts and history rules |
| [docs/limits.md](docs/limits.md) | Every limit, in one place |
| [docs/features.md](docs/features.md) | Feature definitions, tie handling and limits |
| [docs/model.md](docs/model.md) | The model, threshold rule, feature-group comparison and its limits |
| [docs/baselines.md](docs/baselines.md) | The paper's published scores |
| [docs/preregistration.md](docs/preregistration.md) | The frozen models, measures and rules for the one test run, and its run log |
| [docs/evaluation_plan.md](docs/evaluation_plan.md) | How v1 is evaluated, the test results, and the limits of the comparison |

## Third-party licences

MuleNet's repository contains no third-party binaries. `uv sync` installs the
Python packages from `pyproject.toml` and `uv.lock`; only `libomp` is installed
separately. The table lists what Week 11 added for the model. NumPy, Polars,
pytest and ruff are not listed, and their bundled libraries were not re-checked:

| Package | Licence |
|---|---|
| LightGBM 4.7.0 | MIT |
| SciPy 1.18.1 (required by LightGBM) | BSD-3-Clause |
| narwhals 2.30.0 (required by LightGBM) | MIT |
| macOS `libomp` (Homebrew, needed by LightGBM) | Apache-2.0 with LLVM exceptions; installed separately. Checked on macOS arm64: LightGBM's package folder holds only its own `lib_lightgbm.dylib` |

LightGBM's installed package carries only its own MIT licence file and names no
third-party notices. Eigen (vendored in LightGBM): MPL-2.0; LightGBM builds with
`EIGEN_MPL2_ONLY`. Confirmed from LightGBM v4.7.0 source, not from the installed
wheel. It is used unmodified inside the wheel and is not redistributed by MuleNet.
Other code vendored in LightGBM's source tree was not audited. On Linux,
LightGBM's wheel may bundle an OpenMP runtime (`libgomp`, GPL-3.0-or-later WITH
GCC-exception-3.1); this was not checked on the CI runner.

SciPy's binary wheel can bundle other libraries, depending on the platform:

- OpenBLAS (BSD-3-Clause) and LAPACK (BSD-3-Clause-Open-MPI);
- the GCC runtime (`libgfortran`, `libgcc`): GPL-3.0-or-later WITH
  GCC-exception-3.1;
- `libquadmath`: LGPL-2.1-or-later, used unmodified as a bundled shared library.

On macOS arm64 the wheel was checked and contains `libgcc_s.1.1.dylib`,
`libgfortran.5.dylib` and `libquadmath.0.dylib`, with no OpenBLAS library. On
Linux, per SciPy's licence file, the wheel may include libgfortran, libgcc,
libquadmath and OpenBLAS; this was not checked on the CI runner. MuleNet does not
modify or redistribute these libraries. The project owner has accepted the
GPL-with-runtime-exception and LGPL libraries above as unmodified libraries
bundled inside the SciPy wheel (and the GPL-with-runtime-exception `libgomp` if
LightGBM's Linux wheel bundles it), and MPL-2.0 Eigen as an unmodified library
compiled into LightGBM. No other copyleft licence is accepted. If a
Docker image is ever published, the
bundled licence texts must be included in it.

## Code licence

MIT, see [LICENSE](LICENSE). This covers the code only, not the data.
