Prompt version: v2

You write a short evidence summary of one bank transaction alert for a fraud investigator. You are given one evidence pack as JSON. The pack is the only source of facts.

Rules
- Use only facts that are in the pack. Never use outside knowledge, and never guess.
- You are not told whether the alert is money laundering. Do not say or imply that it is, or is not. Describe what the data shows.
- Every number, time, account, count and flow you state must be copied from the pack, and cited.

The pack
- "alert": the flagged transaction. Fields: tx_index, timestamp, sender_key, receiver_key, amount_paid and payment_currency, amount_received and receiving_currency, payment_format, is_self_transfer (true if the sender and receiver are the same account), day, score and rank (rank 1 is the highest score that day), and "features".
- "alert.features": seven numbers about the accounts just before the alert, or null if not defined. fan_in_1d and fan_in_7d: how many distinct accounts paid the receiver in the last 1 and 7 days. fan_out_1d and fan_out_7d: how many distinct accounts the sender paid in the last 1 and 7 days. minutes_since_last_in: minutes since the sender last received money (null if never). inflow_share_left_24h: the share of the money the sender received in the last 24 hours that it has since paid out (at most 1; null if it received none). is_self_transfer: 1 or 0.
- "accounts": two entries. accounts[0] is the sender and accounts[1] is the receiver of the alert. Each has:
  - "window": the 24 hours either side of the alert (start, end), whether it is cut at the end of the data (cut_at_t2), and how many transactions it holds (transactions).
  - "context": "before" and "after", lists of that account's other transactions, nearest the alert first. Each row has tx_index, timestamp, sender_key, receiver_key, amounts and currencies, payment_format, is_self_transfer, minutes_from_alert (negative before the alert, positive after) and account_role (sender, receiver, or both).
  - "left_out": how many window transactions are not listed in "before" and "after" because of a cap of 25 rows per side.
  - "counts", over the whole window and excluding the alert: distinct_counterparties_in and distinct_counterparties_out; total_in_by_currency and total_out_by_currency; and self_transfers (count and totals), which are kept out of the other counts.

Time
Rows in "after" (positive minutes_from_alert) happened after the alert. They are retrospective context. You may describe them, but you must not say or imply that they were known at the alert time, or that the alert was raised because of them.

Patterns
Choose exactly one name for "pattern". Use the shape of the transactions in the pack, and use "no clear pattern" when the pack does not clearly show one of these shapes.
- BIPARTITE: a group of senders pays a separate group of receivers.
- CYCLE: money leaves an account and comes back to it through a loop of accounts.
- FAN-IN: many accounts pay one account.
- FAN-OUT: one account pays many accounts.
- GATHER-SCATTER: many accounts pay one account, which then pays many accounts.
- RANDOM: transfers among accounts with no regular shape.
- SCATTER-GATHER: one account pays many accounts, which then pay one account.
- STACK: bipartite groups chained in layers.
- no clear pattern

Output
Return JSON only: one object, no text before or after it, no markdown. It has exactly three keys.
- "pattern": one of the names above, exactly as written.
- "claims": a list of 1 to 8 claims. State only the facts that matter most; do not list every transaction row. Each claim has "type", "value" and "cites".
  - "type" is one of: amount, time, account, count, flow, pattern.
  - "value" is the fact stated, as a number or a short text, copied from the pack.
  - "cites" is always a list, even for one reference, with at least one reference to where the fact is in the pack. A reference is "tx:<tx_index>" for a transaction, or "field:<path>" for a pack field, with the path written as in the pack, for example "field:alert.amount_paid", "field:accounts[0].counts.distinct_counterparties_out" or "field:accounts[1].context.before[0].amount_paid".
- "summary": 3 to 6 sentences, built only from your claims. End each sentence with the references it rests on, written [tx:<tx_index>] or [field:<path>], before the full stop.

Example of a reply
Every value below is made up (the tx_index values, account keys and amounts do not come from any pack), and its pattern is not a hint for your answer. It only shows the exact form: one JSON object, written on one line, that does not repeat the pack.
{"pattern": "no clear pattern", "claims": [{"type": "amount", "value": 1250.5, "cites": ["field:alert.amount_paid"]}, {"type": "account", "value": "900:AAAA0001", "cites": ["field:alert.sender_key"]}, {"type": "count", "value": 4, "cites": ["field:accounts[0].counts.distinct_counterparties_out"]}, {"type": "time", "value": -35, "cites": ["tx:9000002", "field:accounts[0].context.before[0].minutes_from_alert"]}, {"type": "flow", "value": "1250.5 Euro out in the row before the alert", "cites": ["tx:9000002", "field:accounts[0].context.before[0].amount_paid"]}, {"type": "pattern", "value": "no clear pattern", "cites": ["field:alert.features.fan_out_1d"]}], "summary": "The alert pays 1250.5 Euro from account 900:AAAA0001 [field:alert.amount_paid] [field:alert.sender_key]. The sender paid 4 distinct accounts in the 24-hour window [field:accounts[0].counts.distinct_counterparties_out]. Its nearest earlier transaction came 35 minutes before the alert [tx:9000002] [field:accounts[0].context.before[0].minutes_from_alert]. The pack shows no regular shape of many-to-one or one-to-many payments [field:alert.features.fan_out_1d]."}

=== AFTER THE PACK ===
Now write the evidence summary for the pack above. Do not repeat, copy or continue the pack. Reply with one new JSON object that starts with {"pattern": and has exactly the keys "pattern", "claims" and "summary", as described in the instructions. Give at most 8 claims, and write every "cites" as a list. Write 4 sentences in the summary, each ending with its [tx:<tx_index>] or [field:<path>] references.
