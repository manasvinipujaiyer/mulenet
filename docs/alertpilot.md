# AlertPilot: evidence packs

AlertPilot will draft investigator summaries of MuleNet's top alerts with a local LLM. This is
Week 15: it builds only the **evidence packs** the summaries will be written from. Nothing here
calls an LLM.

## The rule

**Evidence comes from the data, never from the LLM.** Every fact a summary states must come from a
pack, and each pack is built from the transaction data by code. Week 17 checks every claim in a
summary against the data in code. The LLM may phrase and organise evidence. It may not supply any.

Packs hold no label and no true pattern. The pack-building functions in
`src/mulenet/alertpilot/packs.py` (`load_history`, `build_pack`, `build_packs`) never read the
`is_laundering` column or the pattern file, and tests fail if either appears in a pack. The pack
command also refits the model first (`scoring.py`), which reads **train** labels only, to fit it,
and no other label. The answer key (`answer_key.py`) is the only AlertPilot code that reads
validation labels and the pattern file. It does so through MuleNet's `patterns.build_patterns`,
which also reads train labels for matching, as in Week 9. It is separate and never given to the
LLM.

## Which alerts

The development set is the **validation period** (7 and 8 September 2022). No test-period
transaction, label, feature or score is read, and `MULENET_OPEN_TEST` stays unset. The loaders
filter the parquet file by timestamp, and, as for v1, whether the reader touched test-period row
groups on the way was not verified ([limits.md](limits.md)). The one test-period data touched
knowingly is lines of the pattern file: the answer key's parser, as in v1, parses every line of
that file and drops those at or after t2.

- **Model:** MuleNet's second model, with its frozen settings: fitted on 2-6 September, seed 0,
  the seven kept features, the threshold rule unchanged ([model.md](model.md)). It is refitted
  deterministically by the v1 code, and its SHA-256 must equal the second model's seed-0 hash in
  [reports/test_results.json](../reports/test_results.json). If it does not, nothing is scored, no
  pack or report is written, and the command stops with an error. The refitted model file stays on
  disk for inspection.
- **Alerts:** the 100 highest-scoring validation transactions of each day, 200 in all. Equal scores
  are ordered by `tx_index`, ascending. `rank` runs from 1 on each day.

Validation was reused for several MuleNet decisions, so these alerts are a development set, not a
held-out estimate ([limits.md](limits.md)).

## What a pack holds

One JSON file per alert: `data/alertpilot/packs_validation/alert_<tx_index>.json`, with the
number padded to seven digits (git-ignored). The schema is fixed
(`src/mulenet/alertpilot/schema.py`, `schema_version` 1). Every object is
closed: a key the schema does not name makes the pack invalid, and every pack is validated before
it is written.

| Key | Contents |
|---|---|
| `schema_version`, `split` | `1` and `"validation"` |
| `rules` | `window_hours` (24), `cap_per_side` (25), `t2`, and `model_sha256` of the refitted model |
| `alert` | `tx_index`, `timestamp`, `sender_key`, `receiver_key`, `amount_paid`, `payment_currency`, `amount_received`, `receiving_currency`, `payment_format`, `is_self_transfer`, `day`, `score`, `rank`, and `features` |
| `alert.features` | The seven kept features, named as in [features.md](features.md): `fan_in_1d`, `fan_in_7d`, `fan_out_1d`, `fan_out_7d`, `minutes_since_last_in`, `inflow_share_left_24h`, `is_self_transfer`. A missing value is `null` |
| `accounts` | Two entries, the sender first and the receiver second |
| `accounts[].account_key`, `role_in_alert` | The account, and `"sender"` or `"receiver"` |
| `accounts[].window` | `start`, `end`, `cut_at_t2`, and `transactions` (rows in the window) |
| `accounts[].context` | `before` and `after`: lists of context rows |
| `accounts[].left_out` | `before` and `after`: how many window rows were not listed because of the cap |
| `accounts[].counts` | Counterparties and totals, below |

A **context row** has the alert's transaction fields (`tx_index`, `timestamp`, `sender_key`,
`receiver_key`, `amount_paid`, `payment_currency`, `amount_received`, `receiving_currency`,
`payment_format`, `is_self_transfer`) and two more: `minutes_from_alert`, signed (negative is
before the alert), and `account_role`, the account's role in that row: `"sender"`, `"receiver"`,
or `"both"` for a self-transfer.

## Rules for the context and the counts

1. **Window.** From 24 hours before the alert to 24 hours after it, both ends included, and only
   rows with timestamp earlier than t2 (9 September 2022). `cut_at_t2` is true when the window's
   end reaches t2.
2. **Whose rows.** The sender's and the receiver's transactions, as sender or as receiver. The alert
   itself is excluded. A row between the two accounts appears in both lists, with each account's
   own `account_role`.
3. **Before and after.** A row is before the alert if its timestamp is earlier, or equal with a
   lower `tx_index`. Otherwise it is after.
4. **Cap per side.** For each account, up to 25 rows before the alert and up to 25 after, each side
   nearest in time to the alert first (equal times by `tx_index`: higher first before the alert,
   lower first after it). `left_out` records how many window rows each side did not list.
5. **Self-transfers** (sender and receiver the same account) stay in the context, flagged with
   `is_self_transfer`.
6. **Counts** cover the whole window, not only the listed rows, and exclude the alert:
   - `distinct_counterparties_in`: distinct senders of rows the account received.
   - `distinct_counterparties_out`: distinct receivers of rows the account sent.
   - `total_in_by_currency`: sum of `amount_received` per receiving currency.
   - `total_out_by_currency`: sum of `amount_paid` per payment currency.
   - Self-transfers are left out of all four, as they are from history in the v1 features. They are
     counted in `self_transfers`: their number, and the sum of `amount_paid` per payment currency.

Sums are made in whole millionths of a unit, as in the v1 features, and currencies are not
converted.

## Worked example

Made-up data, built by the same code (`tests/alertpilot/example_rows.py`), not real transactions.
Account `A` pays `B` 250 USD at 12:00 on 7 September. Before the alert, `C` paid `A` 40 USD, `A`
paid itself 3 USD, and `A` paid `B` 250 USD three minutes earlier. After it, `A` paid `E` 75.50 USD
and `B` paid `F` 10 EUR an hour later. A test checks that this block equals what the code builds.

<details>
<summary>The pack (about 190 lines)</summary>

<!-- example:begin -->
```json
{
  "schema_version": 1,
  "split": "validation",
  "rules": {
    "window_hours": 24,
    "cap_per_side": 25,
    "t2": "2022-09-09T00:00:00",
    "model_sha256": "0000000000000000000000000000000000000000000000000000000000000000"
  },
  "alert": {
    "tx_index": 100,
    "timestamp": "2022-09-07T12:00:00",
    "sender_key": "A",
    "receiver_key": "B",
    "amount_paid": 250.0,
    "payment_currency": "USD",
    "amount_received": 250.0,
    "receiving_currency": "USD",
    "payment_format": "ACH",
    "is_self_transfer": false,
    "day": "2022-09-07",
    "score": 0.9,
    "rank": 1,
    "features": {
      "fan_in_1d": 1.0,
      "fan_in_7d": 1.0,
      "fan_out_1d": 3.0,
      "fan_out_7d": 3.0,
      "minutes_since_last_in": 30.0,
      "inflow_share_left_24h": null,
      "is_self_transfer": 0.0
    }
  },
  "accounts": [
    {
      "account_key": "A",
      "role_in_alert": "sender",
      "window": {
        "start": "2022-09-06T12:00:00",
        "end": "2022-09-08T12:00:00",
        "cut_at_t2": false,
        "transactions": 4
      },
      "context": {
        "before": [
          {
            "tx_index": 9,
            "timestamp": "2022-09-07T11:57:00",
            "sender_key": "A",
            "receiver_key": "B",
            "amount_paid": 250.0,
            "payment_currency": "USD",
            "amount_received": 250.0,
            "receiving_currency": "USD",
            "payment_format": "ACH",
            "is_self_transfer": false,
            "minutes_from_alert": -3,
            "account_role": "sender"
          },
          {
            "tx_index": 8,
            "timestamp": "2022-09-07T11:55:00",
            "sender_key": "A",
            "receiver_key": "A",
            "amount_paid": 3.0,
            "payment_currency": "USD",
            "amount_received": 3.0,
            "receiving_currency": "USD",
            "payment_format": "ACH",
            "is_self_transfer": true,
            "minutes_from_alert": -5,
            "account_role": "both"
          },
          {
            "tx_index": 7,
            "timestamp": "2022-09-07T11:30:00",
            "sender_key": "C",
            "receiver_key": "A",
            "amount_paid": 40.0,
            "payment_currency": "USD",
            "amount_received": 40.0,
            "receiving_currency": "USD",
            "payment_format": "ACH",
            "is_self_transfer": false,
            "minutes_from_alert": -30,
            "account_role": "receiver"
          }
        ],
        "after": [
          {
            "tx_index": 12,
            "timestamp": "2022-09-07T12:07:00",
            "sender_key": "A",
            "receiver_key": "E",
            "amount_paid": 75.5,
            "payment_currency": "USD",
            "amount_received": 75.5,
            "receiving_currency": "USD",
            "payment_format": "ACH",
            "is_self_transfer": false,
            "minutes_from_alert": 7,
            "account_role": "sender"
          }
        ]
      },
      "left_out": {
        "before": 0,
        "after": 0
      },
      "counts": {
        "distinct_counterparties_in": 1,
        "distinct_counterparties_out": 2,
        "total_in_by_currency": {
          "USD": 40.0
        },
        "total_out_by_currency": {
          "USD": 325.5
        },
        "self_transfers": {
          "count": 1,
          "total_by_currency": {
            "USD": 3.0
          }
        }
      }
    },
    {
      "account_key": "B",
      "role_in_alert": "receiver",
      "window": {
        "start": "2022-09-06T12:00:00",
        "end": "2022-09-08T12:00:00",
        "cut_at_t2": false,
        "transactions": 2
      },
      "context": {
        "before": [
          {
            "tx_index": 9,
            "timestamp": "2022-09-07T11:57:00",
            "sender_key": "A",
            "receiver_key": "B",
            "amount_paid": 250.0,
            "payment_currency": "USD",
            "amount_received": 250.0,
            "receiving_currency": "USD",
            "payment_format": "ACH",
            "is_self_transfer": false,
            "minutes_from_alert": -3,
            "account_role": "receiver"
          }
        ],
        "after": [
          {
            "tx_index": 13,
            "timestamp": "2022-09-07T13:00:00",
            "sender_key": "B",
            "receiver_key": "F",
            "amount_paid": 10.0,
            "payment_currency": "EUR",
            "amount_received": 10.0,
            "receiving_currency": "EUR",
            "payment_format": "ACH",
            "is_self_transfer": false,
            "minutes_from_alert": 60,
            "account_role": "sender"
          }
        ]
      },
      "left_out": {
        "before": 0,
        "after": 0
      },
      "counts": {
        "distinct_counterparties_in": 1,
        "distinct_counterparties_out": 1,
        "total_in_by_currency": {
          "USD": 250.0
        },
        "total_out_by_currency": {
          "EUR": 10.0
        },
        "self_transfers": {
          "count": 0,
          "total_by_currency": {}
        }
      }
    }
  ]
}
```
<!-- example:end -->

</details>

Reading it: `A` has 4 window rows (three before, one after), `distinct_counterparties_out` is 2 (`B`
and `E`; the self-transfer is not a counterparty), `total_out_by_currency` is `{"USD": 325.5}` (250
+ 75.5; the self-transfer's 3 is under `self_transfers`), and the row from `A` to `B` appears in
both accounts' `before` lists.

## The answer key

`src/mulenet/alertpilot/answer_key.py` is the only AlertPilot module that reads validation
labels or the pattern file, through `patterns.build_patterns` (which also reads train labels, for
matching). For each alert in the written packs
it records the laundering label and, if the transaction is in a listed pattern, its true pattern
type and attempt, from MuleNet's existing pattern membership for validation. The key is
`data/alertpilot/answer_key_validation.json` (git-ignored) and is never given to the LLM.
[reports/week15_answer_key.json](../reports/week15_answer_key.json) holds counts only: of the 200
alerts, 95 are laundering, and all 95 are in a listed pattern (56 attempts), while none is
laundering outside the listed patterns. That is in line with the test result that laundering in
no listed pattern was almost never caught ([limits.md](limits.md)), but it means this development
set cannot show how a summary treats a laundering alert with no pattern. Week 19's pattern-naming
score therefore covers listed patterns only.

## Commands

From the repository root, after the v1 data and features exist (see the [README](../README.md)):

```bash
uv run python -m mulenet.alertpilot.packs
uv run python -m mulenet.alertpilot.answer_key
```

The first refits the model, checks its hash, writes the packs and
[reports/week15_packs.json](../reports/week15_packs.json): the number of packs, the context sizes
(minimum, median, maximum rows per pack), how many context lists hold exactly 25 rows, how many
had rows left out, and the left-out rows by side, the runtime, the peak memory and the hash check.
It holds no label.
`lists_holding_exactly_cap_rows` counts lists with exactly 25 rows, whether or not rows were left
out; `lists_with_rows_left_out` counts lists where the window held more rows than were listed; the
two `packs_with_...` keys count packs with at least one such list. The memory limit is
4,096 MiB, as in v1
(the 3 GB figure in [limits.md](limits.md) is v1's rule for revisiting a deviation); the report
records the peak and an `above_limit` flag. The second reads the packs and writes the key and its
counts.

## Planned Week 19 measures

Fixed now, before any LLM output exists, so they cannot be chosen after seeing it. The answer key
([reports/week15_answer_key.json](../reports/week15_answer_key.json)) has 200 alerts: 95
laundering, all in a listed pattern, and 105 that are not laundering.

- **False pattern rate.** On the 105 non-laundering alerts the correct answer is "no clear
  pattern". Week 19 reports how often a pattern is claimed for them.
- **Pattern-naming accuracy.** Scored on the 95 laundering alerts only, all of which are in a
  listed pattern.

## Limits

- **Context after the alert is retrospective.** The features are time-respecting, but the "after"
  rows are transactions that happened later. They are context for an investigator looking back,
  not information a live system had at the alert.
- **Same-minute order.** Timestamps are to the minute, so rows in the same minute are ordered by
  `tx_index`, which follows the file's order, not the true order.
- **The cap hides rows.** Up to 25 rows per side are listed; `left_out` says how many were not, and
  the counts cover all of them.
- **Self-transfers are simple.** One account and one currency per row; amounts are not converted.
- **Development set.** The alerts are validation rows scored by a model whose settings were chosen
  with validation, and the data is synthetic ([limits.md](limits.md)).
- **No label means no judgement.** A pack says what the data shows around an alert, not whether it
  is laundering.
