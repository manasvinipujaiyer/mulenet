# AlertPilot: method and results

AlertPilot drafts investigator summaries of MuleNet's top alerts with a local LLM and checks their
claims in code. This file records it week by week: the evidence packs (Week 15, the sections up to
"Commands", where nothing calls an LLM), the first drafts (Week 16), the claim checker (Week 17),
the retry and filter (Week 18) and the test-period batch (Week 19). The results are summarised in
the [README](../README.md#part-2-alertpilot).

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

The development set is the **validation period** (7 and 8 September 2022). In Weeks 15 to 18 no
test-period transaction, label, feature or score is read, and `MULENET_OPEN_TEST` stays unset
(Week 19 is the one exception; see [Week 19](#week-19-the-test-period-batch)). The loaders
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
type and attempt, from MuleNet's existing pattern membership for validation, with the attempt's
transaction numbers (rows before the test period only). The key is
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

## Week 16: drafts with a local model

One summary was drafted for each of the 200 packs, with no retries. Reports:
[v1](../reports/week16_drafts.json), [v2](../reports/week16_drafts_v2.json) and
[scores](../reports/week16_scores.json). The drafts themselves are git-ignored.

**Model.** `phi4-mini:latest`, digest
`78fad5d182a7c33065e153a5f8ba210754207ba9d91973f57dffa7f487363753`, 3.8B parameters, Q4_K_M,
Ollama 0.40.25. Temperature 0, seed 0, a 12,288-token context and a 1,024-token output cap. The
server was to be started with `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`; the
server log was checked only for the resumed part of v1. The machine has 8 GB of memory
(`sysctl hw.memsize` gave 8,589,934,592 bytes, checked on this Mac on 26 December). The script's default tag is still
`qwen3:4b`, so the reported runs pass `--model`:

```bash
uv run python -m mulenet.alertpilot.drafts --model phi4-mini --prompt-version v1
uv run python -m mulenet.alertpilot.drafts --model phi4-mini --prompt-version v2
uv run python -m mulenet.alertpilot.draft_score
```

**Prompts.**

| Version | File | SHA-256 |
|---|---|---|
| v1 | `prompts/summary_v1.md` | `1266839d494da573f995cc17e2841ebda73394517fe4b9878010a5e071b8be37` |
| v2 | `prompts/summary_v2.md` | `5bd3c3424972ca2acde9e35c05f58ebbcfea0f2ec85a1a0b6316fbfaa2fc69e8` |

**v1 failed on format.** 65 of 200 drafts were format failures: 42 did not match the schema and 23
were cut off at the output cap. Most schema failures wrote `cites` as a string, not a list. The
run was interrupted after 171 drafts and finished with `--resume`, so its wall time, memory and
placement cover the last 29 packs only. It ran before the code took a prompt version.

**v2 changed three things at once**, after v1's failures were seen on the same packs: the summary
schema (without its regex rules) is sent as the output format, claims are capped at 8, and the
prompt asks for `cites` as a list and 4 sentences. So no single change can be credited. v2 had 10
format failures: 8 cut off and 2 schema.

**Timings.** Swap use grew from 716 to 8,710 MiB over the resumed part of v1 and from 2,992 to
9,197 MiB over v2, with the model fully on the GPU. The cause was not established. The times per
pack are what this machine did under memory pressure, not the model's speed.

**Pattern naming.** Prompt tuning stopped here.

| | Accuracy, 95 laundering | False pattern rate, 105 others | the same, valid drafts only |
|---|---|---|---|
| Always FAN-IN | 17 (18%) | 100% | |
| v1 | 15 (16%) | 68% | 71 of 72 |
| v2 | 20 (21%) | 92% | 97 of 99 |

phi4-mini produced valid output for 95% of alerts under v2, but named the true pattern in 21% of
laundering alerts (18% for always answering FAN-IN) and claimed a pattern for 97 of 105
non-laundering alerts, on the validation (development) set; v2 was shaped on these packs. Every
correct name was FAN-IN or FAN-OUT: on the other six patterns both versions named none of 71.
v1's lower false pattern rate comes from its format failures, which claim nothing.

**Were the patterns in the packs?** For each of the 95 laundering alerts, the share of its
attempt's transactions that appear anywhere in its pack (the alert or a listed row, before or
after it). Alerts of one attempt are each counted.

| True pattern | Alerts | Median share | Range | Median without the alert |
|---|---|---|---|---|
| BIPARTITE | 3 | 9% | 9-25% | 0% |
| CYCLE | 12 | 43% | 18-100% | 33% |
| FAN-IN | 17 | 40% | 17-100% | 33% |
| FAN-OUT | 7 | 56% | 44-100% | 50% |
| GATHER-SCATTER | 16 | 38% | 20-88% | 33% |
| RANDOM | 5 | 60% | 27-100% | 50% |
| SCATTER-GATHER | 17 | 32% | 12-93% | 29% |
| STACK | 18 | 10% | 4-25% | 2% |
| All | 95 | 37% | 4-100% | 32% |

Most packs show only part of the attempt, and STACK and BIPARTITE packs show very little beyond
the alert. This limits what any reader of these packs could name. It does not explain all of the
result: some packs of other types show the whole attempt. Appearing in a pack also does not mean
the shape can be recognised from it.

## Week 17: the claim checker's rules

Written and committed before the checker was run on any real draft (the rules commit and the first
run were one chained command, so git's timestamps alone do not show the order). By then a few drafts
had been read (the five v2 setup-check drafts and some v1 failures), so the rules are
not blind to what drafts look like. No model is run and no draft, prompt or setting changes. The
checker reads drafts and packs only, never the answer key or a label. It checks every claim of every
format-valid v1 and v2 draft; format failures have no claims and are reported beside them.

Every claim gets one verdict, `supported`, `unsupported` or `uncheckable`, and one reason. The
checks run in this order: citations, then pattern, then parsing the value, then the type's rule.

**Cited rows.** The rows a claim cites are: the row of each `tx:<n>` (the alert or a listed
context row); the row a field path points into (`accounts[i].context.before[j]...`, or a
transaction field of `alert`); and every row of a cited `before` or `after` list. No other path,
such as `alert.features` or `accounts[i]`, cites a row.

1. **Citations.** Every `tx:` must be the alert or a context row of that pack, and every `field:`
   path must exist in it. One missing cite makes the claim unsupported (`missing_cite`), whatever
   its type.
2. **Amount.** The value is one number, with or without one currency name ("250.00", "1,250.5
   Euro"). Numbers are compared after rounding half up to 2 decimals. It must equal a cited row's
   `amount_paid` or `amount_received`, or a cited currency total (`total_in_by_currency`,
   `total_out_by_currency`, `total_by_currency`). A stated currency must be that amount's currency
   (`currency_mismatch` if only the number agrees). A claim that states no currency is matched on
   the number alone, and such claims are counted. A wrong amount (`amount_mismatch`) within 1% of
   a cited one is also counted as a near miss, and stays unsupported.
3. **Time.** Three forms are read. A timestamp with at least hour and minute must match a cited
   row, or a cited timestamp field, to the minute. "Within N minutes or hours", optionally "of",
   "before" or "after the alert", must hold for every cited row other than the alert, measured
   from the alert. "N minutes or hours before or after the alert", or a bare signed number of
   minutes, must equal a cited row's `minutes_from_alert` or a cited `minutes_since_last_in`
   (`time_mismatch`).
4. **Account.** The value is one account key. It must be the sender or receiver of a cited row,
   or the value of a cited field (`account_mismatch`).
5. **Count.** The value is a whole number, alone or followed by words. If a count field is cited
   (`distinct_counterparties_*`, `self_transfers.count`, `window.transactions`, `left_out.*`,
   `features.fan_*`), the number must equal one of them. Otherwise it is compared with the number
   of distinct cited rows, but only if it stands alone or counts transactions, transfers,
   payments or rows; anything else is `unparsed` (`count_mismatch`).
6. **Flow.** The value names one or two account keys with a direction ("from A to B", "A sent to
   B", "B received from A", "A -> B"). One cited row must have that sender and receiver (or the
   one side named) (`flow_mismatch`). Other numbers in the text, such as an amount, are **not**
   checked. A negated or two-way statement is `unparsed`.
7. **Pattern.** `uncheckable` (`pattern`): pattern names are scored against the answer key.
8. **Unparsed.** A value that none of the forms above reads is `uncheckable` (`unparsed`). The
   uncheckable rate is reported next to every unsupported rate: a high one means the checker is
   weak, not that the drafts are good. A rule that needs a cited row or field and finds none
   gives `unsupported` (`no_cited_row`).

**Rates.** The headline unsupported-claim rate is unsupported / (supported + unsupported). The
report also gives all three verdicts as shares of all claims.

9. **After-alert rows.** Claims citing a row from an `after` list are listed. A summary sentence
   that cites such a row and uses one of these phrases is flagged: "at the time of the alert", "at
   the alert time", "at alert time", "when the alert", "before the alert", "prior to the alert",
   "leading up to", "already", "previously", "triggered", "prompted", "because", "led to". This is
   a heuristic. It misses other wordings, flags a sentence that correctly describes a before-row
   next to an after-row, and does not see after-alert data inside window totals.
10. **Sentences.** Every `[tx:...]` and `[field:...]` in a summary must exist in the pack; one
    that is malformed counts as missing. A citation after the full stop is counted separately as
    formatting, and belongs to the sentence before it.

A supported claim means the stated value agrees with what it cites. It does not mean the claim is
the right thing to say, that its cites are the best ones, or that the summary's sentences agree
with the claims.

**Audit.** 40 v2 claims are drawn with seed 0, as evenly across the three verdicts as their
numbers allow, and marked by a second reader with the checker's verdict hidden. The report gives
agreement by verdict and overall, the overall rate reweighted to v2's verdict mix (the sample is
not proportional), and every disagreement. (Corrected in Week 18: this paragraph first described a
marking by hand. The auditor was an AI, not a person.)

```bash
uv run python -m mulenet.alertpilot.verify
uv run python -m mulenet.alertpilot.verify_audit --sample
uv run python -m mulenet.alertpilot.verify_audit --score
```

The first writes `reports/week17_verify.json`, the second the sample to mark
(`data/alertpilot/audit_sample.csv`, git-ignored), and the third adds the agreement to the report.

## Week 17: results

From [reports/week17_verify.json](../reports/week17_verify.json), on the validation (development)
set. Rates cover format-valid drafts only; v1 had 65 format failures and v2 had 10.

| | v1 | v2 |
|---|---|---|
| Claims (valid drafts) | 755 (135) | 958 (190) |
| **Unsupported, of checkable** | **190 of 608 (31.3%)** | **230 of 739 (31.1%)** |
| Uncheckable, of all claims | 147 (19.5%) | 219 (22.9%) |
| Drafts with an unsupported claim | 93 of 135 (69%) | 129 of 190 (68%) |
| Drafts with a summary citation not in the pack | 42 of 135 (31%) | 54 of 190 (28%) |

v2 fixed much of the format but its claims were not more accurate.

| Claim type, unsupported of checkable | v1 | v2 |
|---|---|---|
| Amount | 8% | 9% |
| Account | 17% | 9% |
| Time | 39% | 40% |
| Count | 42% | 45% |
| Flow (mostly unparsed; see below) | 54% | 67% |

In v2, 68 of the 230 unsupported claims cite something that is not in the pack, so their value was
never compared. No amount was a near miss (within 1%). 23 claims in v1 and 16 in v2 cite a row
after the alert; the word list flagged 2 and 3 sentences.

**Audit.** 40 v2 claims (seed 0) were marked by an AI auditor, not by a person. It was shown each
claim and its cited data as tables, without the checker's verdict, and its answers were relayed and
copied into the CSV. **This measures agreement
between the code checker and a second AI reader, not human verification.** (Corrected in Week 18:
it was first recorded as marked by one person.)

| Checker's verdict | Sampled | Auditor agrees |
|---|---|---|
| Supported | 14 | 14 |
| Unsupported | 13 | 13 |
| Uncheckable | 13 | 3 |
| All | 40 | 30 (75%); 82% reweighted to v2's verdict mix |

All 10 disagreements are flow claims that the checker could not parse and the auditor could judge
(4 supported, 6 unsupported). The 3 agreed uncheckable claims are pattern claims. So where the
checker gave a verdict, the auditor agreed, on a small sample with one AI auditor; its weakness is
that it reads few flow values. The flow rates in the table above cover only the parsed claims (in
v2, 54 of 225), so they do not describe flow claims in general. The rules were not changed after
the results or the audit.

**Known limits of the rules**, found in review and left as written: a positive offset ("10
minutes after the alert") can match `minutes_since_last_in`, which is a time before the alert;
and seconds in a claimed timestamp are ignored. No supported claim in v1 or v2 uses the first wording.

## Week 18: changes measured on unseen alerts

The 200 development packs have been seen through answer-key scores, checker results and an audit,
so they are used for development only. Changes are designed on them, frozen, and measured once on
200 **fresh** alerts: validation ranks 101-200 of each day, with the same model, ranking, tie rule
and pack code ([reports/week18_fresh_packs.json](../reports/week18_fresh_packs.json)). Their answer
key is not read until the last step. The model is `phi4-mini:latest` (digest in
[reports/week18_results.json](../reports/week18_results.json), `run.model`), the one used for the
Week 16 drafts.

**v3.** The prompt is `prompts/summary_v3.md`; the user message also lists the pack's valid field
paths. A flow claim is structured (`from_account`, `to_account`, `amount`, `currency`, `tx_index`,
`cites`), and counts and times must be copied from pack fields, never calculated.

**New checker rule.** A structured flow claim is supported when `tx_index` is a row of the pack
(else `missing_cite`), the two accounts are that row's sender and receiver (`flow_mismatch`), and
the amount and currency are its amount paid or received (`amount_mismatch`, `currency_mismatch`).
Every earlier rule is unchanged. This rule also checks the amount, which the free-text rule does
not, so **v2 and v3 flow rates are not the same measure**. Rates without flow claims are reported.

**Retry.** At most one per draft: the model gets its own reply and the claims marked unsupported
or uncheckable, each with the reason. Claims with the reason `pattern` are not listed. No retry
for a format
failure or when it would not fit the context. A retry that fails the format is dropped and the
first draft kept.

**Filter.** Only supported claims are kept, and only sentences with at least one citation, all of
them cites of kept claims. No unsupported or uncheckable claim is shown; every kept claim is
checked again in `reports/week18_results.json` (`filtered`). The wording of a kept sentence is not
checked.

**Run.** `improve --freeze` records the hashes of the two prompts, the v3 schema and seven code
files (`prompt.py`, `summary_schema.py`, `schema.py`, `verify.py`, `filtering.py`, `drafts.py`,
`improve.py`), and the fresh run refuses to start if any has changed. Not covered by the freeze:
`llm.py` (the request path), `packs.py`, `scoring.py`, `fresh.py`, `results.py`, `fresh_score.py`,
`draft_score.py`, `draft_hashes.py` and the shared helpers (`runtime.py`). The fresh packs have no
hash from before the run; they were hashed afterwards (`pack_hashes`, below). Do not run
`improve --freeze` again: it overwrites the recorded hashes. The model refit's hash is in
[reports/week18_fresh_packs.json](../reports/week18_fresh_packs.json). Packs are
drafted one by one: v2, v3, retry.

**Frozen.** All hashes are in `src/mulenet/alertpilot/frozen_w18.json`.

| Frozen item | SHA-256 |
|---|---|
| `prompts/summary_v2.md` | `5bd3c3424972ca2acde9e35c05f58ebbcfea0f2ec85a1a0b6316fbfaa2fc69e8` |
| `prompts/summary_v3.md` | `c30c6fa78226847bbaf7049b5ac8795e5370556cd9e1befe4962d632c5bd0d41` |
| v3 schema (JSON, keys sorted) | `8f0153eda654808ea7f67a806e2393754ca8fc8d0136d11944237ef800afb187` |

**Development check, 5 packs.** The v3 prompt and the retry were tried on 5 development packs
before the freeze. Its outputs are in the git-ignored `data/alertpilot/w18_dev/`, no committed
report holds them, and this document states no result from them. Two limits are known without
them: the retry may leave a claim out rather than correct it, so claim counts are reported with
every rate, and a summary sentence can cite a supported claim and still word it wrongly.

**Limits.** The fresh alerts score lower than the development alerts (ranks 101-200 against 1-100
of each day) and hold fewer laundering cases: 25 of 200
([reports/week18_results.json](../reports/week18_results.json), `pattern_names.laundering`)
against 95 of 200 in the development set
([reports/week15_answer_key.json](../reports/week15_answer_key.json)). Results may not carry over
to the top-ranked alerts. Lower scores are by construction of the ranks (see `ranks` in the packs
report). **The counts and totals in every pack, and so in every draft here, cover the whole
24-hour window and include rows after the alert**; the claim rates and pattern names below were
produced with those rows visible, so they are not what a system could say at alert time. They
are still validation alerts, not test data.

**Interruption of the fresh run.** (The figures in this paragraph come from the folder listing at
the time and are not recorded in a committed file; the final state is in
[reports/week18_results.json](../reports/week18_results.json).) The fresh run stopped on 22
December at about 03:50, with no process left running; the cause was not recorded. It had saved
163 of 200 packs for v2 and for v3, and 162 retries: the last pack (`tx_index` 4004621) has its v2
and v3 drafts but no retry. All
saved drafts parse as JSON. The run was finished with `improve --set fresh --resume`, which keeps
saved drafts and drafts only the missing ones, so nothing already drafted was redrafted. The
frozen-hash check passed again before it started. All 200 packs now have a v2 draft, a v3 draft
and a retry record. `run.json` is written only when a run ends, so its figures cover the resumed
part only (37 packs plus the one missing retry), not the whole run: wall time 4,497 s (75 min),
LLM server peak memory 3,568 MiB, swap use 1,058 to 5,909 MiB, model fully on the GPU.

## Week 18: results on the fresh alerts

All 200 fresh alerts, same model and settings, no frozen file changed after the freeze. Counts are
in [reports/week18_results.json](../reports/week18_results.json). "v3 + retry" is v3 with its one
retry.

| Measure | v2 | v3 | v3 + retry |
|---|---|---|---|
| Valid drafts (of 200) | 186 | 172 | 172 |
| Format failures (all `cut_off`, except 2 `schema` in v2) | 14 | 28 | 28 |
| Claims | 973 | 962 | 848 |
| Unsupported, of checkable claims | 36.6% (295/805) | 28.7% (270/941) | 16.5% (139/844) |
| Uncheckable claims | 17.3% | 2.2% | 0.5% |
| Same, claims other than flow | 32.7% (229/701) | 31.6% (226/715) | 18.7% (119/638) |
| Drafts with an unsupported claim | 76.9% | 79.7% | 43.0% |
| Sentences kept by the filter | 35.4% (260/734) | 56.0% (437/780) | 67.1% (484/721) |
| Empty summaries after the filter | 24.2% (45/186) | 8.1% (14/172) | 7.0% (12/172) |

**What improved.** The retry did most of it: on claims other than flow, the only like-for-like
rows, v2 and v3 are about the same (32.7% against 31.6% unsupported) and the retry brings it to
18.7%. The retry was used on 143 of the 172 valid v3 drafts and not needed for the other 29. (The
report's `not needed: 57` also counts the 28 format failures, which have no claims to retry.) Part
of the drop is that the retry leaves claims out (962 to 848). The v2
to v3 drop in the overall rate and in flow claims is **not** a like-for-like gain, because the new
flow rule is a different measure (see above). It mainly makes flow claims checkable: uncheckable
falls from 17.3% to 2.2%. The filter shows no unsupported or uncheckable claim: every kept claim
is checked again (`filtered.unsupported_claims_shown` and `uncheckable_claims_shown`, both 0).

**Caveats on the gain.** The retry feedback, the filter and the measure all use the same checker,
so the gain is measured against the checker's own rules. The Week 17 audit covered v2 claims only;
no second reader has marked v3 or retry claims. The pack counts and totals also include rows after
the alert (see Limits above), which applies to every rate in this section.

**Amounts without a currency.** The checker accepts a bare number for an amount claim and
counts it as supported if the number matches. 49 v2, 23 v3 and 22 v3 + retry amount claims had no
currency (`amounts_without_currency`, supported or not), so the amount rates above do not check the
currency for those.

**What got worse.** Format failures doubled from 14 to 28. All 28 are `cut_off`: the structured
v3 reply did not fit in `num_predict` 1024. Nothing frozen was changed to fix them, and the
retry cannot fix them. Time per pack also rose: median 37 s (v2), 54 s (v3), and 82 s for v3
plus retry (the retry figure includes the v3 draft).

**Pattern names did not improve.** Only 25 of the 200 fresh alerts are laundering, and 5 of them
have no listed pattern, so accuracy is scored on 20 alerts. Always answering FAN-IN scores 9 of 20.

| | Naming accuracy (of 20) | False pattern rate, non-laundering (of 175) |
|---|---|---|
| v2 | 10 (0.50) | 156 (0.891) |
| v3 | 9 (0.45) | 144 (0.823) |
| Always FAN-IN | 9 (0.45) | 1.0 |
| Always "no clear pattern" | 0 (0.0) | 0.0 |

On the 20 scored alerts v3 answered FAN-IN every time (one STACK alert was a format failure) and v2
did the same except for one correct FAN-OUT, so both match the always-FAN-IN baseline. The models
name a pattern for 82% to 89% of the alerts that have none. With 20 alerts, the 1-alert gap
between v2 and v3 is not a result. The retry's pattern names were not scored. **These numbers give
no sign that either version reads the pattern from the pack.** The after-alert rows in the pack
counts (see Limits above) were visible to the model, so even a correct name is not an alert-time
prediction.

**The fresh answer key.** It is `data/alertpilot/answer_key_fresh.json`, built from the fresh packs
by `answer_key` and kept outside git. Its file time (21 December, 21:55) is the same as the
packs' and before any fresh draft; the only code here that reads it is `fresh_score`, run last.
The original build command was not recorded, so it was checked afterwards: this command, writing to
temporary paths, gives a key with the same SHA-256 as the file
(`636a834d89a27f1c200003421094ec880e853344d7892e78baaef6d1ad9fef73`):

```bash
uv run python -m mulenet.alertpilot.answer_key --packs-dir data/alertpilot/packs_fresh \
  --key data/alertpilot/answer_key_fresh.json --report data/alertpilot/answer_key_fresh_counts.json
```

The counts file it writes equals `answer_key_fresh_counts.json` except for its `run` timings. The
`--report` path in the command is inferred from that file's name, not recorded. Without these
flags the command reads the development packs and overwrites the development key
(`answer_key_validation.json`) and `reports/week15_answer_key.json`.

**Where the drafts are.** The 600 fresh drafts stay in `data/alertpilot/w18_fresh/`, which is
git-ignored: **they are kept outside git and identified by SHA-256 hashes**, not stored in the
repository. `reports/week18_results.json` (`draft_hashes`) holds the hash of every draft file and
one combined hash per version. The combined hash is the SHA-256 of the lines `<hash>  <file name>`
sorted by file name, which is the output of `shasum -a 256 draft_*.json` run inside the version's
folder, so it can be checked with `shasum -a 256 draft_*.json | shasum -a 256`.
`src/mulenet/alertpilot/draft_hashes.py` writes them. The hashes show whether a set of drafts is
the one measured here; they do not let anyone rebuild a lost draft.

| Version | Drafts | Combined SHA-256 |
|---|---|---|
| v2 | 200 | `0a9361698a7b6d2e6a567abc554074a980b6787283d2e208b02e176831afee5f` |
| v3 | 200 | `c44d6cffcfe518ef6af1e4fb1bfaf53df018be68433edea8d45f434460be3ebb` |
| v3 + retry | 200 | `6b51d3419821acdea71ee4d9f7ff6c1b2ebe9957ae5f2c1e1739f4c0918c18e9` |
| Fresh packs (`pack_hashes`) | 200 | `845e79badd865af6fdd95ff665df4f86cb7570742ccf57a0525582aeb4ced370` |

The packs were hashed after the drafts were made, so the hash shows they are unchanged since then,
not that they were unchanged during the run. `fresh` now refuses to run if packs exist. The
report `reports/week18_fresh_packs.json` was written when `shared_with_development_set` was a fixed
0; the code now computes it, and `pack_hashes.shared_with_development_set` in
`reports/week18_results.json` recounts it from the two sets of pack files afterwards: 0.

## Week 19: the test-period batch

Week 19 runs the version frozen in Week 18 (v3, one retry, the filter, with v2 as the baseline)
once on 200 alerts of the **test period**: the top 100 of 9 September and of 10 September by
MuleNet's headline model, loaded from its saved file. Everything is fixed in
[alertpilot_prereg.md](alertpilot_prereg.md), committed before any test-period pack was built.

**MuleNet's test results are final and are not touched.** `reports/test_results.json` and
`docs/preregistration.md` are committed and unchanged by this work. Reading test-period rows
again, to rank alerts and build packs, does not alter them. The statement that no test-period row
is read holds for Weeks 15 to 18 only. `MULENET_OPEN_TEST=1` is set only for the test-period pack
and answer-key builds.

**Code and commands.** The batch modules are `batch_packs` (saved model, scoring, packs),
`batch_key` (the answer key), `batch` (drafting, through the unchanged `improve.run_packs`),
`batch_measure` (every measure, `reports/week19_batch.json`) and `batch_audit` (the audit).
Drafts, packs and the key stay in the git-ignored `data/alertpilot/`.

```bash
# Before the test packs: the new pack builder must reproduce the 200 development packs.
uv run python -m mulenet.alertpilot.batch_packs --split validation \
  --compare data/alertpilot/packs_validation
# The test-period packs and key: MULENET_OPEN_TEST=1 for these two commands only.
MULENET_OPEN_TEST=1 uv run python -m mulenet.alertpilot.batch_packs --split test
MULENET_OPEN_TEST=1 uv run python -m mulenet.alertpilot.batch_key
# Drafting, with Ollama started with the declared settings (see the README), then the measures.
uv run python -m mulenet.alertpilot.batch
uv run python -m mulenet.alertpilot.batch_measure
uv run python -m mulenet.alertpilot.batch_audit --sample
```

**Details the pre-registration leaves open.**

- The unchanged pack code writes `"split": "validation"` into every pack. The test packs are
  relabelled `"test"` after they are built, so the model is not shown a wrong split, and
  `verify.load_packs` (frozen, validation only) is not used for them.
- No test-period feature file exists, so the scorer computes the seven features with
  `compute_features` over the whole unlabelled history, as `mulenet.testrun` does.
- The `t2` given to the pack code is one minute after the last row of the data.

## Week 19: results on the test-period alerts

The batch ran once on the 200 alerts of 9 and 10 September, with the Week 18 model, settings and
frozen files. Figures are in [reports/week19_batch.json](../reports/week19_batch.json) unless
another source is named. The answer key shows 47 laundering alerts in the top 100 of 9 September
and 40 in the top 100 of 10 September, the two counts in `reports/test_results.json`, so the
pre-registered check passed. `reports/test_results.json` and `docs/preregistration.md` are
unchanged: their hashes equal those in the pre-registration.

**Packs** ([reports/week19_packs.json](../reports/week19_packs.json)). The saved headline model
file matched its recorded hash. Context rows per pack: minimum 0, median 13, maximum 84. The cap
of 25 rows per side left rows out of 13 packs (41,352 rows in all).

### Claims

"v3 + retry" is v3 with its one retry. A rate "of checkable" leaves out uncheckable claims.

| Measure | v2 | v3 | v3 + retry |
|---|---|---|---|
| Valid drafts (of 200) | 191 | 151 | 151 |
| Format failures | 9 (6 `cut_off`, 3 `schema`) | 49 (all `cut_off`) | 49 (all `cut_off`) |
| Claims | 1,058 | 915 | 834 |
| Supported claims | 45.8% (485) | 64.4% (589) | 77.3% (645) |
| Unsupported, of checkable claims | 37.3% (289/774) | 33.9% (302/891) | 21.4% (176/821) |
| Uncheckable claims | 26.8% (284) | 2.6% (24) | 1.6% (13) |
| Unsupported of checkable, claims other than flow | 33.3% (234/702) | 35.7% (235/659) | 21.6% (130/602) |
| Drafts with an unsupported claim | 75.4% (144/191) | 88.1% (133/151) | 58.9% (89/151) |
| Sentences kept by the filter | 28.4% (215/756) | 48.9% (364/744) | 60.2% (419/696) |
| Empty summaries after the filter | 37.7% (72/191) | 6.0% (9/151) | 6.0% (9/151) |
| Summary citations missing from the pack | 102/1,319 | 79/811 | 69/749 |

The filter shows no unsupported or uncheckable claim (every kept claim is checked again).

Unsupported, of checkable claims, by claim type:

| Type | v2 | v3 | v3 + retry |
|---|---|---|---|
| Amount | 14/52 | 4/17 | 0/16 |
| Time | 99/206 | 90/171 | 50/136 |
| Account | 15/234 | 13/150 | 10/149 |
| Count | 106/210 | 128/321 | 70/301 |
| Flow (v2 and v3 rules differ) | 55/72 | 67/232 | 46/219 |

No pattern claim is checkable. 50 v2, 17 v3 and 16 v3 + retry amount claims had no currency, so
for those the currency is not checked.

**What the retry did.** It was used on 138 of the 151 valid v3 drafts, skipped on 2 because it
would not fit the context, and not needed for 11. (The report's `not needed: 60` also counts the
49 format failures.) On claims other than flow, v3 without the retry was no better than v2 (35.7%
against 33.3% unsupported); the lower rate of v3 + retry comes from the retry. It also removes
claims (915 to 834). As in Week 18, the retry, the filter and the measure all use the same
checker.

### Side by side with Week 18

The two sets are not alike. Week 18 used ranks 101-200 of each day in the validation period, with
25 laundering alerts in 200
([reports/week18_results.json](../reports/week18_results.json)). Week 19 uses the top 100 of each
of two test-period days, with 87 in 200. The differences below mix period, ranks and share of
laundering, and no test of them was made.

| Measure | v2, W18 | v2, W19 | v3, W18 | v3, W19 | v3 + retry, W18 | v3 + retry, W19 |
|---|---|---|---|---|---|---|
| Format failures (of 200) | 14 | 9 | 28 | 49 | 28 | 49 |
| Claims | 973 | 1,058 | 962 | 915 | 848 | 834 |
| Unsupported, of checkable | 36.6% | 37.3% | 28.7% | 33.9% | 16.5% | 21.4% |
| Same, claims other than flow | 32.7% | 33.3% | 31.6% | 35.7% | 18.7% | 21.6% |
| Uncheckable | 17.3% | 26.8% | 2.2% | 2.6% | 0.5% | 1.6% |
| Drafts with an unsupported claim | 76.9% | 75.4% | 79.7% | 88.1% | 43.0% | 58.9% |
| Sentences kept | 35.4% | 28.4% | 56.0% | 48.9% | 67.1% | 60.2% |
| Empty summaries | 24.2% | 37.7% | 8.1% | 6.0% | 7.0% | 6.0% |

The frozen version did worse here on the measures that matter most for it: v3 + retry had more
unsupported claims (21.4% against 16.5%), and v3 had 49 cut-off replies against 28. All cut-off
replies hit the `num_predict` limit of 1024, which was frozen.

### Pattern names

Accuracy is over the 87 laundering alerts, all in a listed pattern; the false pattern rate is over
the 113 alerts that are not laundering. A format failure counts as a wrong name and as no pattern.
Intervals are 95% bootstrap intervals (1,000 resamples, seed 0; laundering alerts resampled by
attempt, 50 attempts).

| | Naming accuracy (of 87) | False pattern rate (of 113) | False pattern rate, valid drafts only |
|---|---|---|---|
| v2 | 17 (19.5%; 5.6-35.8%) | 101 (89.4%; 84.1-94.7%) | 101/106 |
| v3 | 10 (11.5%; 1.2-23.5%) | 90 (79.6%; 71.7-86.7%) | 90/90 |
| v3 + retry | 10 (11.5%; 1.2-23.5%) | 88 (77.9%; 69.9-85.0%) | 88/90 |
| Always FAN-IN | 14 (16.1%) | 100% | |
| Always GATHER-SCATTER, the most common true pattern | 22 (25.3%) | 100% | |
| Always "no clear pattern" | 0 | 0% | |

The GATHER-SCATTER baseline was chosen with the answer key, so it favours the baseline.

**These results give no sign that any version reads the pattern from the pack.** On the 87
laundering alerts v2 answered FAN-IN 75 times and v3 54 times (of 61 valid drafts). v3's lower
false pattern rate is not caution: it named a pattern on all 90 of its valid drafts for alerts
that are not laundering, and the other 23 such alerts were format failures.

### Audit

AlertPilot's claims were compared with an auditor's marks. The auditor was a second AI reader, not
a person. It marked 20 claims, drawn with seed 0 from the 645 that v3 + retry's filter keeps. The
sample file does not show the checker's verdicts. All 20 were marked supported, so agreement
between the code checker and the auditor is 20 of 20, with no disagreement to report. **This is
not human verification. No person has checked the checker in Weeks 17-19.** It cannot find a claim
wrongly left out, and 20 claims give no interval.

(Corrected after the Week 19 merge: this section first attributed the marks to the wrong party.)

### Cost

| Per pack, seconds | v2 | v3 | v3 + retry |
|---|---|---|---|
| Median | 35.0 | 61.9 | 84.8 |
| Maximum | 99.9 | 131.0 | 203.5 |
| Total | 7,858 | 13,227 | 18,383 |

The v3 + retry times include the v3 draft. The run was interrupted (below) and `run.json` is
written only at the end, so these cover the resumed part alone: wall time 7,250 s, LLM server peak
memory 3,778 MiB, our process 88 MiB, swap in use 0 before and 3,681 MiB after, model fully on the
GPU.

### Deviations and interruption

- **The drafting run was interrupted.** It started on 24 December at about 13:22 and saved its
  last draft at about 18:38, with 136 of 200 packs done for each of v2, v3 and the retry. On 25
  December no drafting process was running. **The cause was not recorded**; the server log was no
  longer there. It was finished with `--resume`, which the pre-registration allows after a crash,
  with no change to any file or setting; that it was a crash is assumed, not shown. These times and
  counts come from the draft files' timestamps at the time and are not in a committed file.
- **Audit not by the owner.** The pre-registered audit by the project owner did not take place
  as registered: an AI auditor marked the claims.
- **Audit marks.** The auditor gave `s` for supported in the sample file. All 20 were
  expanded to `supported` by a text replacement before scoring, which accepts only full words.
- **Code changed after the run.** The auditor and measure wording in `batch_audit.py` and in
  `reports/week19_batch.json` was corrected. No figure changed.

**Two pre-registered steps.** Neither is recorded in a committed report.

- **Pack builder check.** The new builder's 200 development packs
  (`data/alertpilot/packs_validation_w19check/`) are byte for byte those in
  `data/alertpilot/packs_validation/`, compared again while writing this section. The check
  folder is dated 24 December 12:37, before the test packs (13:15). The owner reports that the
  build was interrupted along the way.
- **Restart.** The owner reports restarting the Mac and Ollama. Whether only Ollama and the
  terminal were open was not recorded.

### Where the drafts are

Drafts, packs and the answer key are in the git-ignored `data/alertpilot/`, identified by SHA-256
(`hashes` in the report, which also holds one hash per file).

| Item | Files | Combined SHA-256 |
|---|---|---|
| v2 drafts | 200 | `5e9f6e5799205029c4589ffda4aa138812778d65d677b4ccb3ddccd1eb67b960` |
| v3 drafts | 200 | `74f4c1462c2f81df5ead14b198a572c9c0eb70c3bae150ef8eea77348bf3e726` |
| v3 + retry drafts | 200 | `efbb994a46667bc6a8ae91b8c0c040a5d02d90677a342b6cecb6e2405d8fb30c` |
| Test packs | 200 | `3da3e5a643eaf26d174fa0429a19d9894809168b15a00155870112630e9c44b3` |
| Answer key | 1 | `5cf9875eac658429cae809ac5319cb05ce68ed27383b4bc7b625845a31867e68` |

## Planned Week 19 measures

Fixed now, before any LLM output exists, so they cannot be chosen after seeing it. The answer key
([reports/week15_answer_key.json](../reports/week15_answer_key.json)) has 200 alerts: 95
laundering, all in a listed pattern, and 105 that are not laundering (development set; the test set
had 87 laundering and 113 other alerts).

- **False pattern rate.** On the 105 non-laundering alerts the correct answer is "no clear
  pattern". Week 19 reports how often a pattern is claimed for them.
- **Pattern-naming accuracy.** Scored on the 95 laundering alerts only, all of which are in a
  listed pattern.

`src/mulenet/alertpilot/draft_score.py` computes both from the saved drafts and the answer key
file, and writes counts only to `reports/week16_scores.json`. It was first written in Week 16,
after the v1 and v2 drafts existed. A format failure counts as a wrong name and as no claimed
pattern, and both measures are also given over valid drafts alone.

## Limits

- **No person has checked the claim checker.** The Week 17 and Week 19 audits were marked by
  an AI auditor and Week 18 had none, so Weeks 17-19 have no human check of the
  checker.
- **Context after the alert is retrospective.** The features are time-respecting, but the "after"
  rows are transactions that happened later. They are context for an investigator looking back,
  not information a live system had at the alert. **The counts and totals are over the whole
  24-hour window, so they also include rows after the alert**, and a count such as "paid 4
  accounts" may include payments made after it. The v3 prompt says "over the whole window" but, as
  it was frozen, does not say this; only the "after" context rows carry its retrospective warning.
  This is a presentation limit, not a model feature.
- **Same-minute order.** Timestamps are to the minute, so rows in the same minute are ordered by
  `tx_index`, which follows the file's order, not the true order.
- **The cap hides rows.** Up to 25 rows per side are listed; `left_out` says how many were not, and
  the counts cover all of them.
- **Self-transfers are simple.** One account and one currency per row; amounts are not converted.
- **Development set.** The alerts are validation rows scored by a model whose settings were chosen
  with validation, and the data is synthetic ([limits.md](limits.md)).
- **No label means no judgement.** A pack says what the data shows around an alert, not whether it
  is laundering.
