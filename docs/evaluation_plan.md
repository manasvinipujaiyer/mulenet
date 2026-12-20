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
- So far, the only thing reported from test labels is the one-time count of
  laundering transactions recorded in the split file. Code also processes them in
  three other ways without reporting anything about them: conversion checks that
  every label, test rows included, is present and is 0 or 1, and reads, sorts and
  writes every raw row; the raw files are hashed as a whole; and the pattern read
  parses the pattern file and drops every row at or after t2.
- Pattern membership for the test period is built when the period is opened, only
  after the pre-registration is committed and only behind `MULENET_OPEN_TEST=1`.
  The pattern read then changes to keep rows at or after t2. Until it does, the
  parsed pattern data holds no test-period rows, and time to detection cannot be
  computed for the test period.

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
  runs; no decision is taken from it. Nothing is computed for the test period yet.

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
