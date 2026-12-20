# Features

Per-transaction network features, computed by
[`src/mulenet/features.py`](../src/mulenet/features.py) for the train and
validation rows (`timestamp < t2`). Test-period rows were featured only inside the one
pre-registered test run, which computed them in memory; no test-period feature file is written.

## Notation

The row being scored is `i`: sender `s`, receiver `r`, time `t`, payment currency
`c`. An account is a bank and account ID together.

**History** `H(i)` is every transaction `j` such that:

- `j` is not `i`;
- `time(j) <= t`;
- `j` is not a self-transfer (its sender and receiver differ).

A **window** of length `w` is `[t - w, t]`, with both ends included. 1 day is 24
hours and 7 days is 168 hours.

## Rules that apply to every feature

- **Same timestamp:** other transactions with the same timestamp as `i` are part
  of its history, whichever is listed first in the data. The row itself never is.
- **Self-transfers:** they are featured like any row and flagged with
  `is_self_transfer`, but they are never history. An account is not its own
  counterparty, and money moved to itself neither arrives nor leaves.
- **Labels and patterns:** neither is read. The history loader drops the label
  column.
- **Identifiers:** account and bank IDs are used only to group history. They are
  not features. Every feature is a number.

## Definitions

| Feature | Formula | Window | Missing value |
|---|---|---|---|
| `fan_in_1d` | Number of distinct senders among `j` in `H(i)` with receiver `r` | 1 day | Never; 0 with no history |
| `fan_in_7d` | As above | 7 days | Never; 0 with no history |
| `fan_out_1d` | Number of distinct receivers among `j` in `H(i)` with sender `s` | 1 day | Never; 0 with no history |
| `fan_out_7d` | As above | 7 days | Never; 0 with no history |
| `minutes_since_last_in` | `t` minus the latest time of a `j` in `H(i)` with receiver `s`, in minutes | All earlier data | Missing if `s` has received nothing |
| `inflow_share_left_24h` | `min(1, paid / received)`, defined below | 24 hours | Missing if `received` is 0 or there is no such inflow |
| `is_round_100` | 1 if amount paid `> 0` and an exact multiple of 100, else 0 | This row | Never |
| `is_round_1000` | 1 if amount paid `> 0` and an exact multiple of 1,000, else 0 | This row | Never |
| `is_self_transfer` | 1 if `s` and `r` are the same account, else 0 | This row | Never |

Note that `fan_in` and `fan_out` count the current counterparty only if it appears
in another transaction in the window.

### Outflow share

Money is not converted between currencies, so only currency `c` is used.

1. **Inflows:** `j` in `H(i)` with receiver `s`, receiving currency `c`, in
   `[t - 24 h, t]`. `received` is the sum of their **amount received**.
2. **Payments:** `j` in `H(i)` with sender `s`, payment currency `c`, with time
   from the earliest of those inflows up to `t`. `paid` is the sum of their
   **amount paid**.
3. The feature is `min(1, paid / received)`.

The row's own payment is not counted: the feature describes what had left before
or alongside it. Payments made before the first inflow in the window do not
count. Amounts are summed in whole millionths of a unit.

### Which amount the round flags use

The **amount paid**, in the payment currency. Payment and receiving currencies
differ in 72,170 of 5,078,345 transactions, about 1.4%
([week9_eda.json](../reports/week9_eda.json)). The flags compare numbers, so
what counts as round means different values in different currencies.

## Strict-minute mode

`compute_features(..., strict_minute=True)` changes one rule: a row's history is every
other non-self transaction **strictly before** its own time, so transactions in the same
minute are never history. This opens the right end of every window, which becomes
`[t - w, t)`, and it applies to the fan counts, the last inflow, the 24-hour inflow window
and the payments counted in the outflow share. Left window ends, window lengths, the
self-transfer rule and the round flags are unchanged.

Timestamps in the train and validation rows are whole minutes, so "strictly before the minute" and "timestamp
< t" are the same thing. The mode refuses any input with a timestamp that is not a whole
minute. It exists for the sensitivity check described in
[evaluation_plan.md](evaluation_plan.md) ("Strict-minute version"). The primary features,
and the files in `data/features/`, still use the rule above.

## Output and memory

`data/features/train.parquet` and `data/features/validation.parquet` hold
`tx_index` and the nine features. `tx_index` is the key for joining back to the
transactions. It follows time order and **must not be used as a feature**.

The command holds the needed columns and its working arrays for every row before
`t2` in memory at once. Only the pass over rows is done in chunks. The recorded
peak is 1,337.1 MB ([week10_features.json](../reports/week10_features.json)).

## Limits

- **Order within a minute:** timestamps are to the minute. A row can use a
  transaction that really happened later in the same minute, which a live system
  could not.
- **Start of the data:** nothing exists before 1 September 2022, so windows and
  look-backs are shorter for early rows. A 7-day window is only complete from
  8 September, after train ends.
- **Different histories:** because of this, the same feature can be distributed
  differently in train and validation for reasons unrelated to behaviour.
- **Train and validation differ:** `minutes_since_last_in` is missing for
  1,000,174 of 3,248,921 train rows (30.8%) and 84,416 of 965,524 validation
  rows (8.7%). Self-transfers are 17.0% of train rows and 2.2% of validation rows
  ([week10_features.json](../reports/week10_features.json)). Week 11 examined
  this ([week11_diagnostics.json](../reports/week11_diagnostics.json)):
  - The self-transfer share is 45.5% on the first day and about 2.1% on every
    later day, train and validation alike. It is not concentrated in a few
    accounts: the ten accounts with the most self-transfers hold 0.07% of train's
    self-transfers and 0.7% of validation's.
  - Comparing train and validation rows whose sender account has the same number
    of earlier transactions (buckets 0, 1, 2–4, 5–19, 20+) removes most of the
    gap in `minutes_since_last_in` missing (22.0 points before, 2.0 after) and in
    the self-transfer share (14.8 points before, 0.8 after). The history count
    ignores self-transfers, so an account that mostly sends to itself stays in
    the low buckets. The match is therefore partly circular for the
    self-transfer share, and that result should be read with care.
  - It does **not** explain `inflow_share_left_24h`: missing for 51.2% of train
    and 44.5% of validation rows, a gap of 6.6 points that becomes 7.7 points in
    the other direction after matching. The remaining gap is concentrated in
    senders with 5 to 19 earlier transactions (11.0% of validation rows), where
    39.6% of train rows and 87.4% of validation rows lack an inflow in the same
    currency in the last 24 hours. It is small for senders with 20 or more
    earlier transactions (87.2% of validation rows): 35.8% against 38.0%. The
    cause is not known and is left as an open question. No feature was changed.
  - Week 12 split the missing values of the 5 to 19 bucket by reason
    ([week12_questions.json](../reports/week12_questions.json)). In validation, 92,565
    of 92,898 have no inflow of any currency in the last 24 hours, and 333 have one
    only in another currency. In train the counts are 377,808 and 11,002 of 388,810.
    So currency is not what drives the gap.
- **Busy senders:** `fan_out` is very skewed. The median of `fan_out_7d` is 2,
  while its 99th percentile equals its maximum, 14,230
  ([week10_features.json](../reports/week10_features.json)). Large values may
  work mainly as a marker for a few very active accounts.
- **Rare round amounts:** the means of `is_round_100` and `is_round_1000` are
  about 0.013% and 0.0014% of rows
  ([week10_features.json](../reports/week10_features.json)), so both are 0 almost
  everywhere.
- **Outflow share:** it does not trace which money left. Every payment after the
  first inflow counts, even one made before a later, larger inflow arrived.
- **Currencies:** money received in one currency and paid out in another is not
  seen by the outflow share.
