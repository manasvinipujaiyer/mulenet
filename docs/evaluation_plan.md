# Evaluation plan (v1)

## What v1 compares

- **Reference:** Table 2 of the NeurIPS 2023 proceedings paper, HI-Small column
  (see [baselines.md](baselines.md)). The closest published method to MuleNet's
  is GFP + LightGBM at 62.86 ± 0.25.
- **Metric:** minority-class (laundering) F1 over transactions.
- **Split:** [`splits/split_v1.json`](../splits/split_v1.json).
- MuleNet claims no new method and no result better than the published ones.

## Split

The paper describes a 60-20-20 temporal split with two timestamps, t1 and t2
(arXiv v3, Section 4, "Data Split"). The authors'
[Multi-GNN code](https://github.com/IBM/Multi-GNN/blob/252b0252afca109d1d216c411c59ff70753b25fc/data_loading.py)
splits by whole days: it picks the two day boundaries whose transaction shares
come closest to 60/20/20. MuleNet reimplements that rule.

| Split | Period | Transactions | Laundering |
|---|---|---|---|
| Train | before 7 Sep 2022 | 3,248,921 | 2,530 |
| Validation | 7–8 Sep 2022 | 965,524 | 1,036 |
| Test | from 9 Sep 2022 | 863,900 | 1,611 |

Counts are from [`split_v1.json`](../splits/split_v1.json).

## The test period

- Every modelling decision is made on train and validation only.
- The test period is scored **once**. The rules for that run are written down in the
  pre-registration, before the test period is opened.
- Loaders refuse the test split unless `MULENET_OPEN_TEST=1`.
- Before the run, the only thing reported from test labels was the one-time count of
  laundering transactions recorded in the split file. Code also processed them in
  three other ways without reporting anything about them: conversion checks that
  every label, test rows included, is present and is 0 or 1, and reads, sorts and
  writes every raw row; the raw files are hashed as a whole; and the pattern read
  parses the pattern file and drops every row at or after t2.
- Pattern membership for the test period was built when the period was opened, after the
  pre-registration was committed and behind `MULENET_OPEN_TEST=1`. The pattern read then
  kept rows at or after t2: 1,240 rows in 183 attempts. Before that, the parsed pattern data
  held no test-period rows. The test-mode read kept every pattern row, including rows before t2
  (see the post-run note in the [run log](preregistration.md#run-log)). The test period has been scored once; see "Test results" below.

## Further results

Alongside F1: results by laundering pattern, investigator measures, an account-level mule
ranking and time to detection. The paper reports no per-pattern results, so those have no
published comparison. The definitions are below.

## Models scored

Two models, described in [model.md](model.md) ("Candidate models for the test period"):
the headline model, fitted on 2–8 September, and a second, fitted on 2–6 September. Both
are scored in the single test run and both are reported whatever they show. The second is
trained on the paper's training period except that 1 September is not used.

F1, results by pattern, the investigator measures, the mule ranking and time to detection
are reported for each model. The headline model's figures are the main ones.

## Results by laundering pattern

Recall at each model's threshold for each of the 8 pattern types (bipartite, cycle, fan-in,
fan-out, gather-scatter, random, scatter-gather, stack), plus a "no pattern" row for
laundering transactions in no listed pattern. Each figure is given with the number of
transactions behind it.

## Investigator measures

Recorded in the [pre-registration](preregistration.md), before the test period is opened.

- **Alert budget:** 100 alerts per day, the 100 highest-scoring transactions of that date
  (for the pooled later dates, see "Days"), whether or not they reach the F1 threshold. Equal scores at the 100th place are ordered by
  `tx_index`, ascending. 100 is an assumption, not an industry standard.
- **Small periods:** if a period has fewer than 100 transactions, all of them are alerts.
- **Reported:** precision and recall among the alerts, and the number of laundering
  transactions caught. Recall's denominator is all laundering transactions in that period.
  A period is 9 September, 10 September or the pooled later dates.
- **Days:** daily measures cover 9 and 10 September only. The later test dates (about 1,108
  transactions in all) are pooled and reported separately from 9 and 10
  September. As an exception to the daily budget, the whole pool has one budget of 100.

## Mule account ranking

A secondary measure, recorded in the [pre-registration](preregistration.md) before the test
period is opened.

- **Ranking:** each account by its highest transaction score as sender in the evaluated
  period.
- **True mule:** an account that sent or received at least one laundering transaction in
  that period.
- **Ties:** equal scores at the 100th place are ordered by account key, ascending.
- **Reported:** precision among the top 100 accounts.

## Time to detection

Superseded in part by clarifications 6–9 and 24 in docs/preregistration.md, which governed the test run.

Reported for both models; the headline model's figure is the main one. The definitions
below apply to each model separately.

These definitions will be used in the pre-registration, before the test period is
opened, as refined by clarifications 6 to 9 and 24 there (the start of the clock, unmatched
rows and the never-flagged denominator, crossing, the detection transaction, and minutes).
Where they differ, the clarifications govern.

- **Model and threshold:** the frozen model named in the pre-registration, scored
  on the rows of the evaluated period. Its threshold is chosen by the same rule as
  in [model.md](model.md): the score that maximises F1 on the data the model was
  fitted on, over the distinct scores of those rows; among equal-F1 candidates,
  the highest; a row is flagged if its score is at least the threshold. The pre-registration names the model, the feature set
  and the fitting data before the test period is opened. The definitions below do
  not change.
- **Evaluated period:** a split. Validation is used while developing; the test
  period is used once, in the pre-registered run.
- **Start of the clock:** the attempt's first transaction in the pattern file, even
  if it lies before the evaluated period.
- **Crossing:** an attempt is marked as crossing if at least one of its
  transactions lies outside the evaluated period (before its start or after its
  end), or if its pattern rows were cut off at t2 in the parsed file. The marker is
  reported with every result.
- **Detection:** the earliest transaction of the attempt within the evaluated
  period that is scored at or above the threshold. Time to detection is the minutes
  from the start of the clock to that transaction, at minute resolution.
- **Never-flagged rate:** the share of attempts with no flagged transaction in the
  evaluated period. The denominator is all attempts in the parsed pattern data (see
  "Partial coverage") with at least one transaction in the evaluated period.
  Crossing attempts are included and marked, and the rate is stated both with and
  without them. An attempt flagged only before the evaluated period counts as
  never flagged in it.
- **Median time to detection:** over flagged attempts only, also stated with and
  without crossing attempts. If no attempt is flagged, it is reported as "none",
  next to the never-flagged rate.
- **Primary definition:** a transaction may use other transactions from the same
  minute. A same-minute transaction counts as available at the alert time.
- **Strict-minute version:** the same measure with the scores **recomputed using
  features that use only strictly earlier minutes**. It is a sensitivity check, not
  a guaranteed bound: the refitted model can score better or worse than the
  primary one. Leaving same-minute transactions out of the alert timing alone is
  not this version and must not be described as a bound or as a strict-minute
  version, because the scores would still have been computed with them. In this
  version every feature's history uses only transactions strictly before the row's
  minute, so other transactions in the same minute are never history. This opens
  the right end of every window in [features.md](features.md): `[t - w, t]`
  becomes history strictly before `t`, and the same applies to the 24-hour inflow
  window and to the payments counted up to `t` in the outflow share. The left
  ends, the window lengths and the self-transfer rule are unchanged. The model is
  refitted on the recomputed features of the same fitting data as the primary
  model, and its threshold is chosen again by the same rule on the recomputed
  scores of those rows.
- **Partial coverage:** the pattern read made in Week 9 drops every row at or after
  t2, so it holds no test-period rows, and an attempt that crosses t2 is only
  partly covered. That coverage applies when validation is evaluated. For the test
  period the pattern read changes when the period is opened (see "The test
  period"): it keeps rows at or after t2. That change is made only after the
  pre-registration is committed and only behind `MULENET_OPEN_TEST=1`, and the
  pre-registration records it and the number of test-period pattern rows and
  attempts it keeps. Without it this measure cannot be
  computed for the test period. Partial coverage is stated wherever the measure is
  reported.
- Computed on validation by the dry run (`reports/week13_dryrun.json`), to show the code
  runs; no decision is taken from it. Computed for the test period in the pre-registered run;
  see "Test results" below.

## Test results

The pre-registered run, once, on the test period (9 September 2022 onward): 863,900
transactions, 1,611 of them laundering. Code commit `58a5db5`, one attempt, 277.77 s, peak
memory 1,713.9 MiB. Every figure is copied from
[`reports/test_results.json`](../reports/test_results.json), rounded to four decimals except
counts and minutes. The headline model is first. No analysis was added to these figures, and no
decision was taken from them.

Test-period pattern rows kept: 1,240 in 183 attempts. No row matched no transaction and none
matched more than one. No laundering transaction is in more than one pattern. No attempt is
without a matched transaction.

### Classification at the threshold

| Model | Training rows | Threshold | Flagged | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|
| **Headline** (2-8 Sep) | 3,099,524 | 0.1008 | 828 | 219 | 609 | 1,392 | 0.2645 | 0.1359 | **0.1796** |
| Second (2-6 Sep) | 2,134,000 | 0.0976 | 1,000 | 215 | 785 | 1,396 | 0.2150 | 0.1335 | 0.1647 |

The headline number is the headline model's seed-0 F1, 0.1796.

### Uncertainty

| Model | Bootstrap 95% interval of F1 | Seeds 0-4: F1 values | Mean ± sd (n − 1) |
|---|---|---|---|
| **Headline** | 0.1579 to 0.1993 | 0.1796, 0.1735, 0.1678, 0.1751, 0.1778 | 0.1748 ± 0.0045 |
| Second | 0.1445 to 0.1840 | 0.1647, 0.1726, 0.1524, 0.1573, 0.1746 | 0.1643 ± 0.0096 |

The bootstrap interval is too narrow, because transactions in one attempt are not independent.

### Alert budget (100 alerts per day)

| Period | Transactions | Laundering | Model | Caught | Precision | Recall |
|---|---|---|---|---|---|---|
| 9 September | 654,467 | 514 | **Headline** | 47 | 0.4700 | 0.0914 |
| | | | Second | 30 | 0.3000 | 0.0584 |
| 10 September | 208,325 | 442 | **Headline** | 40 | 0.4000 | 0.0905 |
| | | | Second | 35 | 0.3500 | 0.0792 |
| Later dates, pooled | 1,108 | 655 | **Headline** | 99 | 0.9900 | 0.1511 |
| | | | Second | 100 | 1.0000 | 0.1527 |

### Mule account ranking (secondary)

215,415 sender accounts were ranked, 100 of them in the top.

| Model | True mules in the top 100 | Precision |
|---|---|---|
| **Headline** | 82 | 0.82 |
| Second | 77 | 0.77 |

### Time to detection

Minutes from the start of the clock. "Never flagged" is out of the attempts counted. For 97 of the 183
attempts the clock starts before 9 September; their earlier rows are included, and nothing is cut off.

| Model | Version | Crossing | Attempts | Never flagged | Rate | Median minutes |
|---|---|---|---|---|---|---|
| **Headline** | primary | with | 183 | 102 | 0.5574 | 3,423 |
| | | without | 86 | 54 | 0.6279 | 1,320 |
| | strict-minute | with | 183 | 98 | 0.5355 | 3,024 |
| | | without | 86 | 52 | 0.6047 | 941 |
| Second | primary | with | 183 | 103 | 0.5628 | 3,032 |
| | | without | 86 | 54 | 0.6279 | 941 |
| | strict-minute | with | 183 | 100 | 0.5464 | 3,198 |
| | | without | 86 | 51 | 0.5930 | 1,638 |

The strict-minute thresholds are 0.1544 (headline) and 0.0970 (second), from each model's own
refit. The strict-minute version is a sensitivity check, not a bound.

### Recall by laundering pattern

| Pattern | Transactions | Headline flagged | Headline recall | Second flagged | Second recall |
|---|---|---|---|---|---|
| BIPARTITE | 66 | 6 | 0.0909 | 8 | 0.1212 |
| CYCLE | 99 | 11 | 0.1111 | 5 | 0.0505 |
| FAN-IN | 123 | 40 | 0.3252 | 48 | 0.3902 |
| FAN-OUT | 131 | 15 | 0.1145 | 15 | 0.1145 |
| GATHER-SCATTER | 381 | 81 | 0.2126 | 81 | 0.2126 |
| RANDOM | 84 | 22 | 0.2619 | 16 | 0.1905 |
| SCATTER-GATHER | 239 | 26 | 0.1088 | 27 | 0.1130 |
| STACK | 117 | 17 | 0.1453 | 14 | 0.1197 |
| no pattern | 371 | 1 | 0.0027 | 1 | 0.0027 |

### Comparison with the paper

HI-Small, minority-class F1 in percent. The published figures are from Table 2 of the NeurIPS
2023 proceedings, as in [baselines.md](baselines.md), which also gives their source. They were
read from the PDF by an AI tool and have not been checked by hand.

| Model | F1 (%) |
|---|---|
| GFP + LightGBM (published) | 62.86 ± 0.25 |
| GFP + XGBoost (published) | 63.23 ± 0.17 |
| **MuleNet headline**, seed 0 | **17.96** |
| MuleNet headline, seeds 0-4 | 17.48 ± 0.45 |
| MuleNet second, seed 0 | 16.47 |
| MuleNet second, seeds 0-4 | 16.43 ± 0.96 |

MuleNet's F1 is below the published figures for both models. MuleNet claims no new method and
no result better than the published ones. The differences between the two, as pre-registered:

- **Split code:** MuleNet reimplements the rule in the authors' GNN code. It has not been
  confirmed that the published results used the same split code or history.
- **History:** MuleNet's is stricter: no transaction later than the one scored. The reference
  GNN graphs hold every edge up to the end of the split's period.
- **Features, model settings and threshold rule:** MuleNet's own.
- **1 September:** not used as training rows by either model.
- **Headline training period:** it also trains on the validation days (7-8 September). The
  second model is trained on the paper's training period apart from 1 September.
- **Seed variation:** the paper appears to use 4 seeds and does not say which spread measure it
  reports. MuleNet uses seeds 0 to 4 and the sample standard deviation.

## LI-Small

LI-Small is reserved for v2. v1 never downloads, loads or reads any LI-Small
file, and the loaders refuse file names starting with `LI-` or `li_`.

## Limits of the comparison

- **Baseline pipeline:** the code checked is the authors' GNN code. We have not
  confirmed that the GFP + LightGBM and XGBoost results used the same split code
  or the same history.
- **History:** MuleNet features may use only transactions at or before the scored
  transaction's time. The reference GNN graphs hold every edge up to the end of
  the split's period, including later ones, which is less strict.
- **Time zones:** the reference code converts timestamps using the machine's time
  zone. MuleNet uses them as written.
- **Days:** the data has transactions on 18 dates; the paper's Table 4 (arXiv v3)
  says 10 days. The last 8 dates hold 1,108 transactions, all in the test period
  ([week9_eda.json](../reports/week9_eda.json)). They are kept, as the reference
  rule keeps them.
- **Laundering count:** the data has 5,177 laundering transactions, 1 in 980.9
  ([split_v1.json](../splits/split_v1.json),
  [week9_eda.json](../reports/week9_eda.json)). The paper's Table 4 gives 3.6K
  and 1 per 981, which do not agree with each other.
- **Pattern coverage:** in train and validation, 1,597 of 3,566 laundering
  transactions (44.8%) belong to no listed pattern
  ([week9_patterns.json](../reports/week9_patterns.json)). Pattern rows at or
  after t2 are left out, so an attempt that crosses t2 is only partly covered;
  the membership file marks such attempts.
