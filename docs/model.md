# Model and ablations

[`src/mulenet/model.py`](../src/mulenet/model.py) fits LightGBM on the nine
[features](features.md) and compares feature groups on the validation days (the Week 11
runs; the Week 12 checks below use the seven kept features and have their own reports). It
reads train and validation rows only. Labels are used to fit on train and to
score on validation. No test-period row is read.

Run from the repository root: `uv run python -m mulenet.model`. The result is
written to `reports/week11_ablation.json`.

## Model

- LightGBM 4.7.0, binary objective, 300 rounds, learning rate 0.05, 63 leaves,
  at least 100 rows per leaf.
- `seed=0`, `deterministic=True`, `force_row_wise=True`. Every other setting is
  the LightGBM default, except `verbose=-1`, which only silences output. Missing
  values are handled by LightGBM itself.
- No class weighting and no early stopping. Validation rows play no part in
  fitting.
- Account and bank IDs are never inputs. `tx_index` is only a join key.

## Threshold

The model is fitted on train and scores the same train rows. The threshold is the
score that maximises minority-class F1 on train, among the distinct train scores
(the highest score if several tie). A row is flagged if its score is at least the
threshold. The threshold is applied unchanged to validation. Train and validation
scores are reported side by side, because a model scored on rows it was fitted on
can look too good and push the threshold up.

F1 is `2TP / (2TP + FP + FN)`, and 0 when that is 0.

## Comparing feature groups

| Group | Features |
|---|---|
| 7-day | `fan_in_7d`, `fan_out_7d` |
| round | `is_round_100`, `is_round_1000` |

Each group is removed in turn and the whole procedure repeated, including a new
threshold. The report gives the validation F1 gain (all nine features minus
without the group) with a 95% interval from a bootstrap of the validation rows:
`numpy.random.default_rng(0)` draws 1,000 resamples, the same draws for every
comparison, with predictions fixed (nothing is refitted). The interval runs from
the 2.5th to the 97.5th percentile of the F1 difference.

**Keep rule:** a group is kept only if its gain is positive and the lower bound
of its interval is above 0. Otherwise it is dropped. A feature that is constant
on train is dropped regardless. Features outside the two groups are not tested: they are kept by default, and
the keep rule decided only the two groups.

## Busy-account check

Busy senders are train senders whose largest `fan_out_7d` is at or above the 99th
percentile of that largest value across train senders. Their rows are removed
from train and validation, the model is refitted, and validation F1 is compared
with the baseline using the same bootstrap draws. Removing rows changes the base
rate, so only this within-run comparison means anything, and a drop in F1 is not
evidence about busy accounts. No decision depends on this check.

## Results on the validation days

From [week11_ablation.json](../reports/week11_ablation.json), one fit per run.

| Run | Train F1 | Validation F1 | Validation precision | Validation recall | Validation TP / flagged | Threshold |
|---|---|---|---|---|---|---|
| All nine features | 0.273 | 0.135 | 0.208 | 0.100 | 104 / 501 | 0.114 |
| Without the 7-day group | 0.165 | 0.035 | 0.025 | 0.061 | 63 / 2,539 | 0.055 |
| Without the round group | 0.275 | 0.136 | 0.162 | 0.117 | 121 / 747 | 0.084 |

Validation has 965,524 rows and 1,036 laundering transactions.

| Group | F1 gain (with minus without) | 95% interval | Decision |
|---|---|---|---|
| 7-day | +0.1001 | 0.0779 to 0.1232 | kept |
| round | −0.0004 | −0.0108 to 0.0092 | dropped |

**Kept features (7)**, of which only `fan_in_7d` and `fan_out_7d` were decided by
the keep rule; the other five were never tested and are kept by default:
`fan_in_1d`, `fan_in_7d`, `fan_out_1d`, `fan_out_7d`,
`minutes_since_last_in`, `inflow_share_left_24h`, `is_self_transfer`.
**Dropped (2):** `is_round_100`, `is_round_1000`. No feature is constant on train.

How to read this:

- "Dropped" means a gain was not shown, not that the flags are useless. They are
  1 in only about 0.013% (`is_round_100`) and 0.0014% (`is_round_1000`) of rows
  ([features.md](features.md)).
- Without the 7-day features the train-chosen threshold falls to 0.055 and
  validation flags 2,539 rows instead of 501. Most of the F1 difference is that
  loss of precision.
- No train row has a complete 7-day window (see [features.md](features.md)), so
  these features are distributed differently in train and validation.
- Validation F1 is about half of train F1. Neither is comparable with the paper's
  F1 on its test period.
- The decisions use the validation days only, and they use validation labels (the
  report says so in `keep_decision_used_validation_labels`). The
  kept set is the same seven features as the "without the round group" run, which
  was fitted on train and scored on validation before the set was kept. The keep
  decision therefore used validation labels, and the validation F1 of that run
  (0.136) is not an independent estimate for the kept set. It has not been checked
  on the test period, which stays locked, and it must be frozen before any
  test-period run.

### Result of the busy-account check

The cutoff is a largest `fan_out_7d` of 8 (99th percentile over train senders), which
gives 6,027 senders. Their rows are (percentages derived from the counts in the
report) 17.8% of train rows and 26.8% of train
laundering rows (679 of 2,530), and 21.9% of validation rows and 19.4% of its
laundering rows (201 of 1,036). With them removed the model reaches validation F1
0.110 on 754,027 rows, which is 0.025 below the baseline's 0.135 (interval −0.046 to
−0.004). The base rate differs between the two, so this is not evidence about busy
accounts, and nothing was decided from it.

## Week 12: checks on the validation days

Validation was used for the keep decisions above and is reused for several further
comparisons in Week 12, so its F1 is optimistic: none of these numbers is a held-out
estimate. All of them use the seven kept features, the settings and the threshold rule
above, one fit per run, and train and validation rows only.

### Strict-minute sensitivity check

From [week12_strict_minute.json](../reports/week12_strict_minute.json). The kept model is
fitted on strict-minute features (history strictly before the row's minute, see
[features.md](features.md)) and compared with the same model on the primary features. It
is a sensitivity check, not a guaranteed bound, and no decision is taken from it.

| Features | Train F1 | Validation F1 | Validation precision | Validation recall | Validation TP / flagged | Threshold |
|---|---|---|---|---|---|---|
| Primary | 0.275 | 0.1357 | 0.162 | 0.117 | 121 / 747 | 0.084 |
| Strict-minute | 0.272 | 0.1396 | 0.191 | 0.110 | 114 / 597 | 0.102 |

The paired difference (strict minus primary) is +0.0039 with a 95% interval from −0.0118
to 0.0197, which includes zero. 8.9% of train rows and 9.3% of validation rows have at
least one kept feature that differs between the two versions; `fan_out_1d` changes most.
The primary fit reproduces the Week 11 "without round" validation F1 exactly.

### Open questions

From [week12_questions.json](../reports/week12_questions.json). Informational: nothing is
decided from these.

**Extreme busy senders.** The 100 train senders with the highest `fan_out_7d` (each one's
maximum, 19 or more; ties by account key) have 278,981 train rows with 401 laundering
transactions, and 102,583 validation rows with 133. With their rows removed from train and
validation, validation F1 is 0.1418 against 0.1357, a difference of +0.0061 (95% interval
−0.0120 to 0.0232). Removing rows changes the base rate, so this is not evidence about busy
accounts.

**7-day features by day.** Each model has its own train threshold.

| Validation date | 7-day window | F1 with | F1 without | Difference (95% interval) |
|---|---|---|---|---|
| 7 September | incomplete | 0.135 | 0.066 | +0.069 (0.036 to 0.102) |
| 8 September | complete | 0.136 | 0.072 | +0.065 (0.036 to 0.095) |

The gain is similar on both dates. This compares scored rows only: both models were fitted on
train, where no window is complete.

### Candidate change: 1 September as training rows

From [week12_candidates.json](../reports/week12_candidates.json). 1 September holds
1,114,921 train rows with 322 laundering transactions. Later rows use its transactions as
history either way.

| Training rows | Train F1 | Validation F1 | Validation precision | Validation recall | Validation TP / flagged | Threshold |
|---|---|---|---|---|---|---|
| 1–6 September | 0.275 | 0.1357 | 0.162 | 0.117 | 121 / 747 | 0.084 |
| 2–6 September | 0.305 | 0.1563 | 0.213 | 0.124 | 128 / 602 | 0.098 |

The gain from leaving 1 September out is +0.0206 (95% interval 0.0053 to 0.0356). By the keep
rule **the exclusion is kept**. The decision used validation labels, so 0.1563 is not an
independent estimate. Train F1 is over different rows in the two runs.

## Candidate models for the test period

Named before the test period was opened and recorded in the
[pre-registration](preregistration.md). Neither was fitted for the test run before it (the
second model's configuration was fitted once, in "Candidate change: 1 September as training
rows"). Both were then fitted and scored in the one test run; the results are in the
[evaluation plan](evaluation_plan.md) and [reports/test_results.json](../reports/test_results.json). Both use the
seven kept features, the settings above and the same threshold rule, each threshold chosen
on that model's own fitting rows.

| Model | Training rows |
|---|---|
| **Headline** | 2–8 September (train and validation without 1 September) |
| Second | 2–6 September (train without 1 September) |

Both are named before the test period is opened, the test period is opened once and both
are scored in that run, and both results are reported whatever they show. The headline is
the model fitted on train plus validation.

**Why this headline:** no train row has a complete 7-day window, while every test row does.
The gap between the two scores includes what that truncation costs but cannot isolate it,
because the headline model also has two more, later days and more laundering examples.

**1 September:** left out of the training rows of both models, by the keep rule above, and
still used as history for later rows' features. It looks like a start-up effect: 45.5% of
its rows are self-transfers, against about 2.1% on other train days. The second model is
for comparison with the published figures: it is trained on the paper's training period
except for this exclusion. Its features, history rule and model are MuleNet's own
([week12_questions.json](../reports/week12_questions.json) holds the daily shares).

**Not built in v1:** short-cycle and 2-hop features.

## Memory

`model.py` and `diagnostics.py` load every row before `t2` (selected columns only)
into memory at once, unlike the chunked pass in `features.py`. The recorded peaks
are 1,299.6 MB for the model run and 1,521.3 MB for the diagnostics. This is an
accepted deviation, to be revisited only if a later run peaks above 3 GB
(the scripts themselves warn above 4 GB)
([week11_ablation.json](../reports/week11_ablation.json),
[week11_diagnostics.json](../reports/week11_diagnostics.json)).

The deviation also covers the Week 12 runs, which peaked at 1,444.5 MB (strict-minute),
1,404.1 MB (open questions) and 892.7 MB (day-0 candidate)
([week12_strict_minute.json](../reports/week12_strict_minute.json),
[week12_questions.json](../reports/week12_questions.json),
[week12_candidates.json](../reports/week12_candidates.json)).

The test run is also an accepted deviation, with its own rule for a high peak in the
[pre-registration](preregistration.md).

## Limits

- The bootstrap treats transactions as independent, though many belong to one
  laundering attempt. The intervals are too narrow.
- The bootstrap ignores fit-to-fit variation: each run is fitted once.
- Validation F1 is not comparable with the paper's test F1. The split, the
  period and the threshold rule differ.
- The threshold is chosen on rows the model was fitted on.
- The first train days have short histories (see the limits in
  [features.md](features.md)).
