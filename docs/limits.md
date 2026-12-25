# Limits

Every limit stated in MuleNet's documents, and AlertPilot's main limits, gathered in one place. Each item links to where it is
explained. Nothing here is new: if a limit changes, change its source document and this list.

## Data

- **Synthetic data only.** HI-Small is IBM's simulated data. Nothing here shows how MuleNet
  would behave on real transactions ([README](../README.md)).
- **Dates and counts differ from the paper.** The data has transactions on 18 dates, while the
  paper's Table 4 (arXiv v3) says 10 days; the last 8 dates hold 1,108 transactions, all in the test
  period. The data has 5,177 laundering transactions (1 in 980.9); the paper's table gives 3.6K
  and 1 per 981, which do not agree with each other
  ([evaluation plan, limits of the comparison](evaluation_plan.md#limits-of-the-comparison)).
- **Pattern coverage.** In train and validation 1,597 of 3,566 laundering transactions (44.8%)
  belong to no listed pattern. In the test period 371 of 1,611 do. In the closed read used for validation, an attempt that
  crosses t2 is only partly covered; in the test run nothing is cut off (see the post-run note in
  the [run log](preregistration.md#run-log))
  ([week9_patterns.json](../reports/week9_patterns.json),
  [evaluation plan](evaluation_plan.md#limits-of-the-comparison)).
- **Time zones.** The reference code converts timestamps with the machine's time zone; MuleNet
  uses them as written ([evaluation plan](evaluation_plan.md#limits-of-the-comparison)).

## Features

- **Order within a minute.** Timestamps are to the minute, so a row can use a transaction that
  really happened later in the same minute ([features](features.md#limits)).
- **Start of the data.** Nothing exists before 1 September 2022, so early windows are short, and
  a 7-day window is complete only from 8 September. The same feature is therefore distributed
  differently in train and validation, and every test row has a complete window while no train
  row does ([features](features.md#limits), [model](model.md#candidate-models-for-the-test-period)).
- **Train and validation differ** in `minutes_since_last_in`, the self-transfer share and
  `inflow_share_left_24h`. The last gap is unexplained and left as an open question
  ([features](features.md#limits)).
- **Busy senders.** `fan_out` is very skewed, so large values may mostly mark a few very active
  accounts ([features](features.md#limits)).
- **Rare round amounts.** `is_round_100` and `is_round_1000` are 1 in about 0.013% and 0.0014%
  of rows, and both were dropped ([features](features.md#limits),
  [model](model.md#comparing-feature-groups)).
- **Outflow share and currencies.** The outflow share does not trace which money left, and
  money received in one currency and paid in another is not seen. The round flags compare
  numbers across currencies ([features](features.md#limits)).
- **Seven simple features.** Short cycles and 2-hop features are not
  built in v1 ([model](model.md#candidate-models-for-the-test-period)).

## Model and validation

- **Validation was reused.** It was used to keep or drop feature groups and to decide to leave
  out 1 September, and for several Week 12 comparisons, so validation F1 is optimistic and not a
  held-out estimate ([model](model.md#week-12-checks-on-the-validation-days)).
- **The threshold is chosen on fitting rows,** which can look too good and push it up
  ([model](model.md#threshold)).
- **Bootstrap intervals are too narrow.** They treat transactions as independent, though many
  belong to one laundering attempt, and they ignore fit-to-fit variation
  ([model](model.md#limits)). The same applies to the test-period interval.
- **Validation F1 is not comparable with the paper's test F1** ([model](model.md#limits)).
- **Busy-account checks.** Removing rows changes the base rate, so a change in F1 is not
  evidence about busy accounts ([model](model.md#result-of-the-busy-account-check)).
- **Memory.** The Week 11 and Week 12 runs and the test run hold every needed row or column in
  memory at once. This is an accepted deviation, to be revisited only if a run peaks above 3 GB
  ([model](model.md#memory)).
- **Units.** "MB" in earlier reports and documents means MiB, as the code computes it
  (`mulenet.runtime.peak_memory_mb`). The older reports and documents were left as they are.

## The test run

- **One run.** One split, one attempt, one fit per seed. The result is a single draw of the
  pre-registered procedure ([pre-registration](preregistration.md#run-log)).
- **The gap to the paper is unexplained.** MuleNet's F1 is far below the published figures, and
  no analysis here separates the listed differences
  ([evaluation plan](evaluation_plan.md#comparison-with-the-paper)).
- **Pooled later dates.** Only 1,108 transactions, of which 655 are laundering. Their alert
  precision (0.99 and 1.00) reflects that makeup, not model skill
  ([evaluation plan](evaluation_plan.md#alert-budget-100-alerts-per-day)).
- **The 100-alert budget is an assumption,** not an industry standard
  ([evaluation plan](evaluation_plan.md#investigator-measures)).
- **Laundering in no listed pattern was almost never caught:** 1 of 371 transactions for both
  models ([evaluation plan](evaluation_plan.md#recall-by-laundering-pattern)).
- **Strict-minute is a sensitivity check,** not a guaranteed bound: the refitted model can score
  better or worse ([evaluation plan](evaluation_plan.md#time-to-detection)).
- **Time to detection** covers 183 attempts, for 97 of which the clock starts before 9 September
  (their earlier rows are included, and nothing is cut off); more than half are never flagged
  ([evaluation plan](evaluation_plan.md#time-to-detection-1)).
- **Reads of the test period before it was opened** (clarification 38 of the
  [pre-registration](preregistration.md)): conversion read, sorted and wrote every raw row and
  checked the labels; the one-time per-split count of laundering transactions was run once with
  `MULENET_OPEN_TEST=1`; the Week 9 descriptive statistics covered all days without labels; later
  code scans the whole file lazily, and whether the reader touched test row groups was not
  verified; the pattern read parsed and dropped rows at or after the test period. No test label
  or pattern row was knowingly used, and none was used to choose a model, feature or measure.
- **Pattern-read wording.** The pre-registration says the test read "keeps rows at or after t2";
  the code kept every row. See the post-run note in the [run log](preregistration.md#run-log).
- **Run log.** One attempt, no crash, no re-run, no corrected run, and no departure from the
  pre-registration found ([run log](preregistration.md#run-log)).

## Comparison with the paper

- **Different pipeline.** The paper's baseline code was not run. The code checked is the
  authors' GNN code, and it has not been confirmed that the GFP + LightGBM and XGBoost results
  used the same split code or history
  ([evaluation plan](evaluation_plan.md#limits-of-the-comparison)).
- **History is stricter** in MuleNet: the reference graphs hold every edge up to the end of the
  split's period, later ones included.
- **The ± is not defined** in the paper. It appears to use 4 seeds and may not be a standard
  deviation; MuleNet uses seeds 0 to 4 and the sample standard deviation
  ([baselines](baselines.md#how-these-numbers-were-read)).
- **Baseline figures were read by an AI tool** from the PDF twice and cross-checked against arXiv
  v3. Nobody has checked them by hand, and the arXiv v1 figures were read the same way. arXiv v2
  was not checked ([baselines](baselines.md#how-these-numbers-were-read)).
- **No published results by pattern,** so the per-pattern results have no comparison
  ([baselines](baselines.md#no-results-by-laundering-pattern)).

## AlertPilot

- **Synthetic data only,** as for MuleNet ([README](../README.md#alertpilot-limits)).
- **One small model,** `phi4-mini` (3.8B), run locally; the results say nothing about other models
  ([Week 16](alertpilot.md#week-16-drafts-with-a-local-model)).
- **The checker grades its own retry and filter,** so the gain is measured against the checker's
  own rules ([Week 18 results](alertpilot.md#week-18-results-on-the-fresh-alerts)).
- **No person has checked the checker.** The Week 17 and Week 19 audits were by an AI reader, and
  Week 18 had none. The Week 19 audit sampled only claims the checker accepted
  ([audit](alertpilot.md#audit)).
- **The checker's rules have known gaps,** and a supported claim is not necessarily the right thing
  to say ([rules](alertpilot.md#week-17-the-claim-checkers-rules)). The wording of a kept sentence
  is not checked ([Week 18](alertpilot.md#week-18-changes-measured-on-unseen-alerts)).
- **Counts and totals include rows after the alert,** and "after" rows are retrospective context
  ([limits](alertpilot.md#limits)).
- **Order within a minute** follows the file, not the true order
  ([limits](alertpilot.md#limits)).
- **Packs often show only part of a laundering attempt**
  ([Week 16](alertpilot.md#week-16-drafts-with-a-local-model)).
- **Sets are not alike.** Week 18 and Week 19 differ in period, ranks and share of laundering
  ([Week 19](alertpilot.md#side-by-side-with-week-18)).
- **Week 19 read the test period again,** after the one test run, to rank alerts, build packs and
  build an answer key from its labels and patterns, as pre-registered; MuleNet's results are
  unchanged ([Week 19](alertpilot.md#week-19-the-test-period-batch)).
- **The Week 19 run was interrupted** and resumed; the cause was not recorded, and `run.json`
  figures cover the resumed part only ([deviations](alertpilot.md#deviations-and-interruption)).
- **Timings were taken on an 8 GB machine, some under memory pressure,** and are not the model's
  speed ([Week 16](alertpilot.md#week-16-drafts-with-a-local-model)).

## Licences

- Third-party licences were checked on macOS arm64 only; Linux wheels were not checked on the CI
  runner, and NumPy, Polars, pytest and ruff were not re-checked
  ([README](../README.md#third-party-licences)).
