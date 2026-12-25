# AlertPilot, Week 19: pre-registration of the test-period batch

Written and committed **before any test-period pack is built**. Everything below is fixed now.
Nothing in it may change after this commit; anything done differently is reported as a deviation
at the end of the batch report. Every result is reported whatever it shows.

## What this is

One final batch of AlertPilot drafts on 200 alerts of MuleNet's **test period**, using the version
frozen in Week 18 (v3, one retry, the filter) and v2 as the baseline. It measures how that
version behaves on alerts it has never been developed or measured on. It does not tune anything.

**The test results of MuleNet are final and are not touched.** `reports/test_results.json` and
`docs/preregistration.md` are committed and are not changed by this work. Reading test-period
rows again, to rank alerts and build packs for AlertPilot, does not alter those results or the
v1 test run. At the end of the batch `git diff main -- reports/test_results.json
docs/preregistration.md` must be empty. Their SHA-256 values now are:

| File | SHA-256 |
|---|---|
| `reports/test_results.json` | `e711c68d1414e659036de8856da0e96038c707a2df67728525b4e45a1aa7434f` |
| `docs/preregistration.md` | `6702fbd9fe80c273fa06854884b6f67b43da5deb093b26e538548708671260d4` |

This also ends the statement in [alertpilot.md](alertpilot.md) that no test-period row is read:
that held for Weeks 15 to 18 and does not hold for this batch.

## Frozen, unchanged

- Prompts, schema, checker, retry and filter: the ten hashes in
  `src/mulenet/alertpilot/frozen_w18.json`. The batch refuses to start if any differs.
- Model: `phi4-mini:latest`, digest
  `78fad5d182a7c33065e153a5f8ba210754207ba9d91973f57dffa7f487363753` (the Week 16 digest),
  Ollama started with `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`, temperature 0,
  seed 0, `num_ctx` 12288, `num_predict` 1024. The batch refuses to start if the digest or any
  setting differs from `reports/week18_results.json` (`run.model`, `run.settings`).
- Pack code: `src/mulenet/alertpilot/packs.py` and `scoring.py`, unchanged. Window 24 hours
  either side, at most 25 context rows per side, counts over the whole window.

## Alerts

- **Model:** MuleNet's **headline** model (fitted on 2 to 8 September, seed 0, the seven kept
  features), **loaded from its saved file**
  `models/attempt-1/test_headline_seed0.txt`, not refitted.
  Its SHA-256 must equal `models.headline.model_files.primary.seed_0.sha256` in
  `reports/test_results.json`, which is
  `e3912ba8b0256f84bc611c27b3e89f7bb9dfdd8f14262ebfc367ab2871976f5d`. If it does not, **stop**:
  nothing is scored and nothing is written.
- **Scores:** the saved model scores every test-period transaction. Its features are computed by
  `mulenet.features.compute_features` over the history up to the end of the data, exactly as
  `mulenet.testrun` does, and are the seven kept features.
- **Alerts:** the 100 highest scores on **9 September** and the 100 highest on **10 September**,
  200 in all. Equal scores are ordered by `tx_index`, ascending, as in `scoring.top_alerts`.
  Alerts on later dates are not used.
- This is the same ranking rule as `reports/test_results.json`, whose `alerts` section records 47
  laundering transactions among the top 100 of 9 September and 40 among the top 100 of 10
  September. Step 3 checks that the answer key shows the same two counts. If it does not,
  **stop and ask**.

## Packs

- Built by the Week 18 pack code, unchanged: `scoring.top_alerts`' output goes to
  `packs.build_packs`.
- **Context rows may come from any date in the data.** The `t2` argument of `build_packs` is one
  minute after the last timestamp in the data, so no row is cut off. (In Weeks 15 to 18 it was the
  end of the validation period.) A window that reaches the end of the data is flagged by
  `cut_at_t2`, as before. As in Week 18, the counts and totals cover the whole 24-hour window and
  so include rows after the alert; this is the accepted, documented limit.
- The model hash recorded in each pack is the headline seed-0 hash above.
- Packs hold no label. The answer key is built from the same packs by the answer-key code, with
  the test split as its source, and is **not read until Step 3**.
- **New code.** Loading the saved model, scoring the test period and reading test labels for the
  key need small new modules (a test-period pack builder, a test-period answer key, the batch
  runner, the measures, the audit sampler). They do not edit `packs.py`, `scoring.py`, any frozen
  file or any committed report. They are written and committed with tests **before** the first
  test-period pack is built, and the pack builder is first run on the **validation** period with
  the second model's saved file, where it must reproduce the 200 development packs
  (`data/alertpilot/packs_validation/`) byte for byte. If it does not, it is fixed on validation
  data and the check repeated. After this, no code changes except to a crash as in the failure
  rules.
- `MULENET_OPEN_TEST=1` is set **only** for the test-period pack build and the answer-key build,
  and unset everywhere else.

## Versions run

v2 (baseline) and v3 with its one retry, each **once**, pack by pack in the order v2, v3, retry,
exactly as in Week 18. The filter is applied to v3 + retry. No second run, no reruns of single
packs and no choice among runs.

## Measures

All computed in code from the saved drafts and the answer key, and written to
`reports/week19_batch.json`. Counts are given with their denominators.

1. **Format failures** by kind (`cut_off`, `schema`, and any other), per version.
2. **Claims:** the number of claims and, for each version (v2, v3, v3 + retry), supported,
   unsupported and uncheckable counts and rates; **unsupported of checkable**; overall and by
   claim type (`amount`, `time`, `account`, `count`, `flow`, `pattern`); and the same for claims
   other than flow, because the v2 and v3 flow rules are different measures.
3. **Drafts with an unsupported claim**, of valid drafts.
4. **Filtered output** (v3 + retry): unsupported and uncheckable claims shown (each kept claim is
   checked again), claims kept, sentences kept, empty summaries, each with its denominator.
5. **Pattern names**, for v2, v3 and v3 + retry (the `pattern` field of each draft):
   - **Pattern-naming accuracy** on laundering alerts in a listed pattern.
   - **False-pattern rate** on non-laundering alerts: the share for which a pattern is named.
   - Both given over all drafts (a format failure counts as a wrong name and as no pattern) and
     over valid drafts only, with the three baselines of `draft_score.baselines`: always
     FAN-IN, always the most common true pattern (chosen with the key, so it favours the
     baseline), always "no clear pattern".
   - **Intervals:** 95% percentile bootstrap, 1,000 resamples, seed 0. The unit is the
     **attempt**: all laundering alerts of one attempt are resampled together. Alerts that are not
     laundering are one unit each. Laundering alerts in no listed pattern are left out of the
     accuracy and counted. No significance tests.
6. **Cost:** time per pack (median, maximum, total) for each version, total wall time, peak
   memory of the LLM server and of our process, and swap in use before and after.
7. **Hashes:** SHA-256 of every draft file and one combined hash per version, of every pack file
   and one combined hash, and of the answer-key file. Drafts, packs and the key stay outside git.
8. **Side by side:** the Week 18 fresh numbers (`reports/week18_results.json`) next to the Week 19
   numbers, in the final report, with their different sizes and periods stated.

## Human audit

20 claims from the **filtered output** of v3 + retry (the claims that are shown), drawn with seed 0:
the ids `<tx_index>-<claim number in the v3 + retry draft>` are sorted, and
`random.Random(0).sample(ids, 20)` picks them. The sample file shows each claim and the data it
cites, and **not** the checker's verdict or reason. It is marked **by hand by the project owner**.
Agreement is the share of the 20 claims marked supported; **every disagreement is reported** with
the owner's note. This is the only human check of the checker. It can find a claim marked
supported that is not, and it cannot find a claim wrongly left out, because the sample is drawn
from the claims the checker accepted. Twenty claims is a small sample and gives no interval.

## Order of the steps

1. This pre-registration, committed.
2. New code, its tests and the validation-period check of the pack builder, committed.
3. After a restart with only Ollama and the terminal open: build the 200 test-period packs and the
   answer key; draft v2, v3 and the retry; apply the filter.
4. Measure, write `reports/week19_batch.json`, check the two laundering counts above against the
   answer key, and generate the audit sample. The batch then waits for the owner's marks.

## Failure rules

- A **crash** may be resumed with `--resume`, keeping the saved drafts, with no change to
  anything.
- **Any other problem means stop and ask:** a hash mismatch, a changed frozen file or setting, the
  two laundering counts not matching, a pack that fails validation, a drafts folder that does not
  cover the 200 packs, or a result that looks wrong.
- No change to prompts, schema, checker, retry, filter, model or settings after this commit.
- Anything done other than as written here is listed as a deviation in the final report.

## Deviations

Added after the batch. The text above is unchanged.

- **The owner audit did not take place as registered.** "Human audit" above says the 20 claims are
  marked by hand by the project owner. An AI auditor marked them instead. The result is
  agreement between the code checker and that auditor, not human verification. No person has
  checked the checker in Weeks 17-19.

### Post-run note, 26 December 2026

Every deviation and gap recorded in the
[deviations section of the Week 19 report](alertpilot.md#deviations-and-interruption):

- **The drafting run was interrupted** at 136 of 200 packs and finished with `--resume`, with no
  change to any file or setting. **The cause was not recorded**, so that it was a crash, which the
  failure rules allow to be resumed, is assumed and not shown. The run time and memory figures
  cover the resumed part only.
- **The audit was not by the owner.** The claims were marked by an AI auditor (Claude, in the
  planning chat).
- **The audit marks were entered as `s`** and expanded to `supported` by a text replacement before
  scoring.
- **Code changed after the run:** the auditor and measure wording in `batch_audit.py` and in
  `reports/week19_batch.json` was corrected. No figure changed.
- **The pack builder check has no committed record.** The 200 rebuilt development packs are byte
  for byte the originals. The owner reports that the build was interrupted along the way.
- **The restart is only partly recorded.** The owner reports restarting the Mac and Ollama;
  whether only Ollama and the terminal were open was not recorded.

