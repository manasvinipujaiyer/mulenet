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
- The test period is scored **once**, after a pre-registration written in
  Week 12.
- Loaders refuse the test split unless `MULENET_OPEN_TEST=1`.
- So far, the only thing reported from test labels is the one-time count of
  laundering transactions recorded in the split file. Code also processes them in
  two other ways without reporting anything about them: conversion checks that
  every label, test rows included, is present and is 0 or 1, and the raw files
  are hashed and filtered as a whole.
- Pattern membership for the test period is built when the period is opened in
  Week 12.

## Further results

Planned alongside F1: results by laundering pattern, investigator measures
(alerts per day at a fixed budget, precision among the top alerts, time to
detection) and an account-level mule ranking. The paper reports no per-pattern
results, so those have no published comparison. Exact definitions are fixed
before the test period is opened.

## Time to detection

Fixed in Week 11, before the test period is opened. These definitions will be used
unchanged in the Week 12 pre-registration.

- **Measure:** for a laundering attempt in the pattern file, the minutes from its
  first transaction to the earliest of its transactions that is scored at or above
  the threshold, at minute resolution.
- **Primary definition:** a transaction may use other transactions from the same
  minute. A same-minute transaction counts as available at the alert time.
- **Bound:** the same measure with the scores **recomputed using features that use
  only strictly earlier minutes**. Leaving same-minute transactions out of the alert
  timing alone is not a bound and is not called one, because the scores would still
  have been computed with them.
- **Attempts that are never flagged** are reported as a rate and left out of the
  median.
- **Attempts that cross t2** are only partly covered, because pattern rows at or
  after t2 are left out. This is stated wherever the measure is reported.
- Nothing is computed for this measure yet.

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
