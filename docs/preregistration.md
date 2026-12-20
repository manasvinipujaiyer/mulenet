# Pre-registration of the v1 test run

Written before the test period was opened. It restates and freezes decisions already made in
[model.md](model.md) and [evaluation_plan.md](evaluation_plan.md) without changing them, and
adds rules they did not cover: uncertainty, and how empty, unmatched and overlapping cases are
handled.
Feature definitions are in [features.md](features.md).

The features, the exclusion of 1 September from training and the second model's training rows
were chosen using validation labels, so their validation scores are not independent estimates.

**Code commit:** 58a5db5

## Data and split

- Data: `HI-Small_Trans.csv` and `HI-Small_Patterns.txt`, with the hashes in
  [data_sources.json](../data_sources.json).
- Split: [split_v1.json](../splits/split_v1.json). The evaluated period is the test split,
  every transaction from 9 September 2022 (`timestamp >= t2`): 863,900 transactions, 1,611 of
  them laundering.
- A test row's features may use train, validation and earlier test-period transactions
  (including others in the same minute, except in the strict-minute version).
- Dates are by timestamp: 2–8 September is `2022-09-02 00:00 <= timestamp < t2`, 2–6 September
  is `2022-09-02 00:00 <= timestamp < t1`, 9 September and 10 September are those calendar
  days, and the later test dates are `timestamp >= 2022-09-11 00:00`.

## Models

| Model | Training rows | Role |
|---|---|---|
| **Headline** | 2–8 September | Main figures |
| Second | 2–6 September | Comparison with the paper's training period |

- 1 September is not used as training rows by either model. It is still history for later
  rows' features.
- **Features (7):** `fan_in_1d`, `fan_in_7d`, `fan_out_1d`, `fan_out_7d`,
  `minutes_since_last_in`, `inflow_share_left_24h`, `is_self_transfer`. Account and bank IDs
  are never inputs.
- **LightGBM 4.7.0:** binary objective, 300 rounds, learning rate 0.05, 63 leaves, at least
  100 rows per leaf, `seed=0`, `deterministic=True`, `force_row_wise=True`, `verbose=-1`,
  every other setting at its default. No class weighting and no early stopping.
- **Threshold:** for each model, on its own fitting rows: the score that maximises
  minority-class F1 over the distinct scores of those rows; the highest score if several tie.
  A row is flagged if its score is at least the threshold.

## Measures

Every measure is reported for both models. The headline model's figures are the main ones.

### Classification at the threshold

Minority-class (laundering) F1 over test transactions, `2TP / (2TP + FP + FN)` and 0 when
that is 0, with precision and recall. The seed-0 F1 of the headline model is the headline
number.

### Uncertainty

Both are reported, for each model.

- **Bootstrap:** a 95% interval on each model's test F1. One generator,
  `numpy.random.default_rng(0)`, makes 1,000 draws of `integers(0, n, size=n)` over the `n` test
  transactions, the same draws for both models, with the seed-0 predictions fixed. The interval
  runs from the 2.5th to the 97.5th percentile, as on validation. It is too narrow, because transactions in one attempt
  are not independent.
- **Seed variation:** each model is fitted with seeds 0 to 4, everything else fixed, with each
  fit's threshold chosen by the same rule on its own fitting rows. The mean ± standard deviation
  (sample, n − 1) of test F1 is reported. This is close in kind to the paper's ±
  but not the same: the paper appears to use 4 seeds and does not say which spread measure it
  reports (see [baselines.md](baselines.md)). These settings use no
  row or feature sampling in training; the seed affects the rows sampled to build histogram bins.
  The spread may be small and understate other variation.

The seed-0 fit is the pre-registered model for every other measure.

### Alert budget

- 100 alerts per day: the 100 highest-scoring transactions of the date, whether or not they
  reach the threshold. 100 is an assumption, not an industry standard.
- Periods: 9 September, 10 September, and all later test dates pooled. The pool has one budget
  of 100 and is reported separately.
- Equal scores at the 100th place are ordered by `tx_index`, ascending. A period with fewer
  than 100 transactions has all of them as alerts.
- Reported: precision and recall among the alerts, and the number of laundering transactions
  caught. Recall's denominator is all laundering transactions in the period.

### Mule account ranking (secondary)

- Each account is ranked by its highest transaction score as sender in the test period.
- A true mule is an account that sent or received at least one laundering transaction in the
  test period.
- Equal scores at the 100th place are ordered by account key, ascending.
- If the test period has fewer than 100 sender accounts, all are ranked, and the count is
  reported.
- Reported: precision among the top 100 accounts.

### Time to detection

The definitions in [evaluation_plan.md](evaluation_plan.md) ("Time to detection") apply, as
refined by clarifications 6 to 9 and 24, to each model separately. They are the authoritative
text; the list below is only a summary:

- the clock starts at the attempt's earliest matched transaction (clarification 6);
- detection is the attempt's earliest matched test transaction scored at or above the threshold, in
  minutes from the start of the clock;
- the never-flagged rate is over all attempts with at least one matched test transaction
  (clarification 7); the median
  is over flagged attempts only; both are stated with and without crossing attempts;
- if no attempt is flagged, the median is reported as "none", next to the never-flagged rate;
- **primary:** features may use other transactions from the same minute;
- **strict-minute (sensitivity check, not a bound):** features use only strictly earlier
  minutes; each model is refitted on those features of its own training rows, with its
  threshold chosen again by the same rule.

### Recall by laundering pattern

Recall at each model's threshold for each of bipartite, cycle, fan-in, fan-out,
gather-scatter, random, scatter-gather and stack, plus a "no pattern" row for laundering
transactions in no listed pattern (see clarification 7 for rows that match no transaction or
more than one). Each figure is given with the number of transactions behind it.

- A laundering transaction in more than one pattern counts in each of those patterns' recall.
  The number of such transactions is reported.
- The "no pattern" row counts only transactions in no pattern.

### Pattern matching

Test pattern rows are matched to transactions as for train and validation. Rows that match no
transaction, or more than one, are left out of membership. The two counts are reported
separately. Only exact matches are used: no relaxed matching, such as ignoring leading zeros in
bank codes, adds a row to membership.

## Comparison with the paper

HI-Small, NeurIPS 2023 proceedings, Table 2, minority-class F1 in percent
(see [baselines.md](baselines.md); the figures were read from the PDF by an AI tool and not
checked by hand):

| Published model | F1 (%) |
|---|---|
| GFP + LightGBM | 62.86 ± 0.25 |
| GFP + XGBoost | 63.23 ± 0.17 |

Known differences:

- **Split code:** MuleNet reimplements the rule in the authors' GNN code. It has not been
  confirmed that the GFP results used the same split code or history.
- **History:** MuleNet's is stricter: no transaction later than the one scored. The reference
  GNN graphs hold every edge up to the end of the split's period.
- **Features, model settings and threshold rule:** MuleNet's own.
- **1 September:** not used for training.
- **Headline training period:** it also trains on the validation days (7–8 September). The
  second model is trained on the paper's training period apart from 1 September.

MuleNet claims no new method and no result better than the published ones.

## The test run

The code that builds test-period features, matches test-period patterns, loads test rows and
scores every measure is written, tested on made-up data and merged before the test period is
opened. Its merge commit is the code commit above.

**Memory:** The memory limit is 4 GB (4,096 MiB, as MEMORY_LIMIT_MB in the code); the report
threshold is 3 GB. The run records its peak. A peak above 3 GB is reported. If the run completes with a
peak above 4 GB, that is reported as a breach of the limit; the results stand and there is no
re-run. The needed columns of every row, test rows included, are held in memory at once, and
only the feature pass is chunked. This is an accepted deviation from lazy or chunked processing.

**Nothing seen before the end:** until `reports/test_results.json` is written, the run writes
nothing about results, to the screen, logs or files: no test scores, metrics, partial metrics
or counts derived from test labels or test patterns. Error messages must not include them,
with the one exception of clarification 5. Test
pattern membership is held in memory and not saved before then, and every count named in this
document, including the pattern counts, is written only in that file. The file is written in
one atomic step, so it is either complete or absent.

**Failure:** if the run fails before writing `reports/test_results.json` (out of memory or any
other crash), no result has been seen. The failure and its cause are recorded in the run log
below. Only the memory handling or the bug is changed, without touching models, features,
thresholds, measures, tie rules or any other definition in this document. That change is
reviewed and merged, and the run is made once more. After any later failure, work stops and the
project owner is asked. A count mismatch with the split file (clarification 22) is the exception:
work stops and the project owner decides.

**Attempts:** After opening there are at most three attempts: the run, one re-run after a
crash, and one corrected run after a bug. At most two of them can produce results (the run and
the corrected run). Here "the run" means the first attempt or, if that crashed, its re-run. A
crash on the re-run, or any further failure or bug, means stop and ask; no further attempts
without approval.

1. **Pattern read:** it changes to keep rows at or after t2, only behind
   `MULENET_OPEN_TEST=1`. The numbers of test-period pattern rows and attempts it keeps are
   recorded in `reports/test_results.json` and then copied here. The pattern-read change is part
   of the step 2 code commit and takes effect only with MULENET_OPEN_TEST=1.

   Test-period pattern rows and attempts kept: 1,240 rows in 183 attempts. No row matched no
   transaction and none matched more than one.
2. The test period is scored in **one run**. The only exceptions are the re-run after a failure,
   above, and the corrected run after a bug, in item 5.
3. All results are reported, whatever they show.
4. No model, measure or definition changes after the test period is opened.
5. A bug is code that does not do what this document says; correcting it is not a change under
   item 4. A bug found after opening that does not stop the run is reported with its fix, and
   with the results both before and after the fix. If it is found before the results are
   written, the run is first left to finish.

   There is at most one corrected run. The two results are reported side by side. The corrected
   one is labelled "run after the test period was opened, to fix <bug>", states what changed,
   and does not replace the original. Any further bug is reported and work stops: there are no
   further runs without the project owner's approval.

## Clarifications made before the test period was opened

Written on 2026-12-20, during the review of the step 2 code and before the test period was
opened. They settle points the rules above left open. They change no model, feature,
threshold, measure or tie rule. Where one refines wording of
[evaluation_plan.md](evaluation_plan.md), it says so, and the clarification governs where the
two differ, whatever else this document says of that plan.

1. **Cut-off marker.** In the test-mode pattern read no attempt is cut off at t2, so the marker
   is false for every row by definition. Whether an attempt crosses the evaluated period is
   decided as in clarification 8, where the marker is always false in the test run.
2. **Temporary results file.** The result is still written in one atomic step, through
   `reports/test_results.json.tmp`.
   - The entry point refuses to start if that `.tmp` file exists.
   - After a crash, a leftover `.tmp` file is deleted unread, and its existence is recorded in
     the run log. Nobody opens it.
3. **Corrected run.** The original `reports/test_results.json` is committed straight after the
   run, before any corrected run, and the clean-tree check stays: the file is not excluded from
   it. The corrected run writes `reports/test_results_corrected.json`, never overwrites it, and
   is allowed once. Its models are saved apart from the original's (clarification 28).
4. **Re-run after a crash** (`--rerun-after-crash`):
   - It needs that `reports/test_results.json` does not exist.
   - It needs a committed entry in the Run log, headed `### Attempt 1 (crashed)`, with the lines
     `- Commit:`, `- Failure:`, `- Cause:`, `- Fix:` and `- Leftover temporary file:` (yes or
     no), each given once. The commit is the first attempt's.
   - The code changes only as the failure rule above allows: the memory handling or the bug,
     and only after the fix is merged through review. The entry point cannot check what
     changed, so review holds it to that. The run records the pre-registered code commit, the
     first attempt's commit and the new commit.
   - It is allowed once: it is refused if the Run log has a `### Re-run after crash` entry, and
     unless exactly one attempt folder exists, that of the crashed first attempt.
   - Once the re-run has written its result, a docs-only commit adds its `### Re-run after
     crash` entry to the Run log with the results. A corrected run after a re-run needs that
     entry, because it tells the entry point that two attempt folders are accounted for.
5. **Row counts.** Before scoring, the evaluated period's row count and laundering count are
   checked against [split_v1.json](../splits/split_v1.json) (863,900 and 1,611 for the test
   split). On a mismatch the run stops and its error shows the expected and observed counts,
   which is the one exception to the rule above: the expected counts are public in the split
   file, and the observed ones are shown so that a wrong split is seen. Nothing else about the
   test data is printed.
6. **Start of the clock.** It refines the evaluation plan's "the attempt's first transaction in
   the pattern file": it is the earliest timestamp among the attempt's matched transactions.
7. **Unmatched pattern rows.** This refines the evaluation plan's never-flagged denominator.
   Unmatched rows are left out of membership, as above, so a laundering transaction listed
   only in unmatched or ambiguous rows is in the "no pattern" row. An attempt with
   a pattern row in the evaluated period but no matched transaction in it is left out of the
   never-flagged denominator and of the median. The number of such attempts is reported, for
   each version of the measure, with the other time-to-detection figures.
8. **Crossing.** This refines the evaluation plan's crossing marker. An attempt crosses the evaluated period if at least one of its matched
   transactions lies outside it, or its pattern rows were cut off at t2 in the closed-mode read (the marker
   is always false in the test run, clarification 1).
   Unmatched rows do not make an attempt cross.
9. **Detection transaction.** This refines the evaluation plan's detection. It is always a matched transaction. An unmatched or ambiguous
   pattern row cannot be one.
10. **More than one pattern.** A laundering transaction in two or more patterns counts once in
    each of those patterns' recall. The number of such transactions is reported.
11. **Strict-minute refits.** Each model's strict-minute refit uses seed 0 only: two refits in
    all, one for each model.
12. **Flagged only before the period.** An attempt flagged only before the evaluated period
    counts as never flagged in it, as in the evaluation plan. No change.
13. **Timestamps off a whole minute.** Before any scoring, alongside the row-count check, every
    evaluated-period timestamp is tested for being a whole minute. If any is not, the run does
    not crash and does not round. The strict-minute time to detection is reported as "not
    computed", with the number of non-whole-minute rows, and everything else is computed as
    planned. The strict-minute refit is then not made either. This covers the evaluated period.
    Every row of the history was already whole-minute in validation, and conversion parses
    minutes only, so no strict-minute crash is expected.
14. **Attempt limit.** It is enforced by procedure (the existing-file checks and the Run log)
    and by the attempt folders (clarification 30). The project owner approves any further run.
15. **Dry-run report.** `reports/week13_dryrun.json` is committed. No decision is taken from it.
    It leaves out the split of time to detection by crossing, which the results file reports
    (main text, "Time to detection"). The number of attempts that cross the edge of a period
    depends on where the pattern file is cut at t2, so it is not published before the results.
16. **Model hashes.** The SHA-256 hash of every fitted model file is published in the results
    file (see clarification 26).
17. **Percentile method.** The bootstrap interval uses NumPy's default (linear) percentile
    method.
18. **Writing the result.** `write_once` needs a file system with hard links, as on macOS. If
    the write fails, that is a failure before results are written, under the failure rule.
19. **What "read" means.** Until the test period is opened, no row at or after t2 is kept or
    scored. The pattern file is still read line by line, and the timestamp of a dropped row is
    parsed to decide that it is dropped.
20. **Crashed corrected run.** It is not retried. Work stops and the project owner is asked.
    If it is logged, it goes under its own heading, `### Corrected run crashed`, never under
    `### Attempt 1 (crashed)` or `### Re-run after crash`.
21. **Crashed first run.** It produces no result. The next attempt is the one re-run
    (clarification 4). If the re-run crashes, work stops and the project owner is asked.
22. **Count mismatch.** A mismatch with the split file (clarification 5) is a failure. Work
    stops and the project owner is asked. There is no re-run for it: the owner decides. This is
    procedure: the entry point cannot tell a count mismatch from another crash.
23. **Leftover temporary file.** The crash entry in the Run log says, on its required
    `- Leftover temporary file:` line, whether a `.tmp` file was left over. A re-run checks that
    the line is there. Nobody opens the file.
24. **Minutes.** This refines the evaluation plan's "at minute resolution". Time to detection is in minutes as exact decimals. Nothing is rounded.
25. **Median.** The median of an even number of values is the mean of the two middle values.
26. **Models saved and hashed.** Every fitted model is saved and its SHA-256 hash is in the
    results file: seeds 0 to 4 of both models, and the strict-minute refit of each, 12 files in
    all. If the strict-minute refit is not computed (clarification 13), 10 files.
27. **Error messages.** Where the rules above say error messages show no counts, clarification
    5 is the exception: its message shows the expected and observed counts, and nothing else.
28. **Model folders.** Each attempt saves its model files in its own folder,
    `models/attempt-<n>/`, and no file is overwritten. The files and hashes of earlier attempts
    stay on record.
29. **Dry run.** A dry run is not an attempt. It does not count towards the three, and it is
    exempt from the run's preconditions: the flag, the clean tree, the Run log, the
    leftover-file checks, the code-commit check and the pattern-file hash.
30. **Attempt folders.** Every check that parses, counts or scores no test-period row runs
    first: the flag, the clean tree, the leftover `.tmp` file, the code commit, the Run log,
    the training windows and the pattern-file hash (which reads the file's bytes, test rows
    included, without parsing any). A refusal there is not an attempt and creates no folder, and its reason is always
    shown. Then the attempt creates its `models/attempt-<n>/` folder, before any test-period
    row is parsed. Everything that parses, counts or scores test-period rows runs inside an
    attempt: the pattern read and its pattern-type check, the row and laundering counts, the
    whole-minute check, the features and all the measures, so a crash at any point after the folder
    still counts as an attempt. The entry point refuses any attempt once `models/attempt-3`
    exists, and refuses an ordinary run if an earlier attempt folder exists. It refuses a
    re-run unless exactly one attempt folder exists, and a corrected run if there are more
    folders than the original run accounts for: one, or two when the Run log has the re-run
    entry.
31. **Unlogged crash.** A crash that was not logged is still an attempt. The next attempt must
    log it first (clarification 4).
32. **Killed run.** An out-of-memory kill is a crash. It is logged with the failure "killed".
33. **Zero denominators.** A precision, recall or rate whose denominator is zero is reported as
    0.0, next to its counts.
34. **Model files.** They are kept locally in the git-ignored `models/attempt-<n>/`. Only their
    hashes are published. A dry run saves its models in `models/dry-run/`.
35. **Side-by-side report.** If a corrected run exists, `mulenet.compare_runs` writes
    `docs/test_run_comparison.md` from `reports/test_results.json` and
    `reports/test_results_corrected.json`. It lists every value of both files under its path,
    adds no analysis, and a test checks that the table matches both files. It does nothing if
    there is no corrected run.
36. **Filling in this document.** The code commit above is filled in by a docs-only commit
    after the step 2 merge and before the run, because the run refuses to start without it.
    The counts at item 1 of the test run and the Run log are filled in by a docs-only commit
    after the results commit.
37. **What may change after the step 2 merge.** In this document, only the code-commit line, the
    test-period pattern counts at item 1 of the test run and the Run log. The run refuses to
    start if the code differs from the code commit in `src`, `tests`, `.github`, `splits`,
    `data_sources.json`, `pyproject.toml`, `uv.lock`, `.python-version`, `docs/model.md`,
    `docs/features.md` or `docs/evaluation_plan.md`. A corrected run and a re-run after a crash
    are exempt from that check, because their code changes by design. Review, not the code,
    holds those changes to the memory handling or the bug (clarification 4).
38. **Reads of test-period rows before the test period was opened.** Here "opened" means the
    test run of this document. These are the reads known to touch test-period rows, and all
    predate the step 2 code.
    - Conversion read, sorted and wrote every raw row, all columns, test rows included. It
      checked that every label is present and is 0 or 1, and reported nothing about the test
      rows. The raw files were hashed as a whole.
    - The split was computed from the timestamps. The one-time count of rows and laundering
      transactions per split, test included, read the labels only to count them. That command
      needs `MULENET_OPEN_TEST=1` (`split.py`). It was run once, with the flag set, using
      `uv run python -m mulenet.split`; the resulting `split_v1.json` was committed on 1
      December 2026 (`be1a48e`). The run date itself is known only from that commit. The flag
      was set for that count only. The counts are in `split_v1.json` (863,900 rows and 1,611 laundering
      transactions for test).
    - The Week 9 descriptive statistics over all days, test days included, were computed
      without labels: counts by date, payment format, currency and account, the
      self-transfer count and the first and last timestamps. They are in
      `reports/week9_eda.json`, with the laundering counts copied from the split file. The
      account summary over all rows is in `reports/week9_load.json`, and the per-account
      transaction counts are in `reports/week9_eda.json`.
    - Later code reads train and validation rows only, through loaders that refuse the test
      split. It scans the whole file lazily and filters by timestamp. Whether the reader
      touched test-period row groups on the way was not verified.
    - The pattern read parsed the pattern file and dropped every row at or after t2, without
      reporting anything about them.

    No test label or test pattern row was knowingly used, and no model, feature or measure was
    chosen with them. The project owner accepts this list.

## Run log

### Test run

- **Attempts:** 1. The run wrote `reports/test_results.json`. There was no crash, no re-run and
  no corrected run.
- **Commits:** code commit `58a5db5`. The run was made at `a26bbc5`, which differs from it only
  in the code-commit line of this document. The results file was committed alone, in `a9aaa62`.
- **Run:** 277.77 s. Peak memory 1,713.9 MiB, not above the 3 GB report threshold and not above
  the 4,096 MiB limit.
- **Leftover temporary file:** none was found.
- **Flag:** `MULENET_OPEN_TEST=1` was set for that one command only.
- **Departures from this document:** none found.

**Post-run note (20 December 2026):** the test-mode pattern read kept every pattern row, including
rows before t2, as clarification 1 implies. The wording "keeps rows at or after t2" describes the
change from the closed read, not a filter. This did not affect any result.
