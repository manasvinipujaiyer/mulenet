# Model and ablations

[`src/mulenet/model.py`](../src/mulenet/model.py) fits LightGBM on the nine
[features](features.md) and compares feature groups on the validation days. It
reads train and validation rows only. Labels are used to fit on train and to
score on validation. No test-period row is read.

Run from the repository root: `uv run python -m mulenet.model`. The result is
written to `reports/week11_ablation.json`.

## Model

- LightGBM 4.7.0, binary objective, 300 rounds, learning rate 0.05, 63 leaves,
  at least 100 rows per leaf.
- `seed=0`, `deterministic=True`, `force_row_wise=True`. Every other setting is
  the LightGBM default. Missing values are handled by LightGBM itself.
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
on train is dropped regardless. Features outside the two groups are not tested.

## Busy-account check

Busy senders are train senders whose largest `fan_out_7d` is at or above the 99th
percentile of that largest value across train senders. Their rows are removed
from train and validation, the model is refitted, and validation F1 is compared
with the baseline using the same bootstrap draws. Removing rows changes the base
rate, so only this within-run comparison means anything, and a drop in F1 is not
evidence about busy accounts. No decision depends on this check.

## Limits

- The bootstrap treats transactions as independent, though many belong to one
  laundering attempt. The intervals are too narrow.
- The bootstrap ignores fit-to-fit variation: each run is fitted once.
- Validation F1 is not comparable with the paper's test F1. The split, the
  period and the threshold rule differ.
- The threshold is chosen on rows the model was fitted on.
- The first train days have short histories (see the limits in
  [features.md](features.md)).
