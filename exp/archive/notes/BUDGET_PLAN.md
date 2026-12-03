# Running Phase 2 on a $200 budget

Ledger: `exp/results/spend.csv`. Every call appends tokens and cost, and
`call_claude.py` refuses to start a call that would cross the cap
(`--budget`, or `EXP_BUDGET_USD`). Spent so far on pilots: **$2.44 / 5 calls**.

## First, the constraint nobody mentioned

$200 of Anthropic credits buys the **Claude arm only**. GPT and Gemini bill
separately, so the three-model comparison in the design needs two more budgets
of roughly the same size. Decide now which study you are running:

- **A. One model, done properly** — full Claude arm, 5 samples, all 11 bugs.
  Fits in $200 with room to spare. The research question becomes "can an LLM
  do this, and on which bug classes", which the calibration data already makes
  interesting. Cross-model comparison is future work.
- **B. Three models, thin** — $200 split three ways is ~1-2 samples each, which
  gives no variance estimate on a task this nondeterministic. Not recommended.

This plan assumes **A**.

## The lever that does not work

Cutting `effort` is the obvious way to save money. Measured on A4 / 2b_1,
n=1 per level:

| effort | output tokens | cost/call | compiled | detected | false positive |
|--------|---------------|-----------|----------|----------|----------------|
| low    | 2,783  | $0.07 | yes | **0/5** | 0/5 |
| medium | 10,455 | $0.26 | yes | 5/5 | **5/5 deadlock on CLEAN** |
| high   | 28,625 | $0.72 | yes | 5/5 | 0/5 |

Only `high` produced a valid detector. `low` found nothing; `medium` found the
bug but also hung on correct code, so it fails the false-positive gate. n=1, so
treat it as a strong hint rather than a result - but do not plan the budget
around cheap effort. Run the study at the default (`high`) and spend the
savings elsewhere.

## Where the money actually comes from: the Batch API

Batch is 50% off and the replies are not needed interactively. Phases 2a and 2b
are pure fan-out - every prompt is independent and known up front - so they are
a perfect fit. This is the single biggest saving available and it costs nothing
scientifically.

| Phase | Calls | Standard | Batch (50%) |
|-------|-------|----------|-------------|
| 2a  (8 prompts x 5 samples)  | 40  | $27  | **$14** |
| 2b  (33 prompts x 5 samples) | 165 | $122 | **$61** |
| 2c  (refinement, interactive) | ~55 | $40 | n/a |
| **Total** | **~260** | $189 | **~$115** |

Leaves roughly **$85** of headroom for retries, a second pass, or extra samples.

## Phase 2c: do not refine what cannot be found

Calibration says A1, A2, A5 and N1 are invisible to Taskflow's own 194-case
suite over 20 reps on both architectures. Burning 3 refinement iterations x 5
samples x 3 prompts on each of those is ~$130 to confirm what we already know.

- **1 iteration** on A1, A2, A5, N1 - enough to record whether the model
  recognises it cannot win, which is itself a result.
- **3 iterations** on N5 only (0/5 quick, 4/20 deep - the one genuinely
  intermediate bug, where refinement can plausibly change the outcome).
- **0 iterations** on A4, N2, N3, N4, N4b - already detected at 5/5.

## Order of operations, with a gate after each

```
export EXP_BUDGET_USD=200

# 1. Phase 2a - reasoning. 40 calls, ~$14 batched.
./bin/run_models.py --phase 2a
#    GATE: score hypothesis recall by hand before spending on 2b.
#    If the model cannot name the injected bugs on clean source, 2b is
#    unlikely to pay for itself and the study should be rescoped.

# 2. Phase 2b - test generation. 165 calls, ~$61 batched.
./bin/run_models.py --phase 2b
for each response: extract_test.py -> eval_test.sh -> score.py
#    GATE: check the A3 control. If generated tests routinely flag A3,
#    the false-positive story is the headline and 2c matters less.

# 3. Phase 2c - refinement, per the tiering above. ~$40.
```

## What still has to be built

1. **Batch API support** in `call_claude.py` (`client.messages.batches.create`,
   poll `processing_status`, key results by `custom_id`). Without it the run
   costs $189 instead of $115. Half a day, saves ~$74.
2. **Phase 2c wiring** - `make_prompt.py` already accepts `--test` and
   `--output`; the loop that picks non-detecting tests and feeds them back is
   not written.
3. **Hypothesis scoring sheet** - generate a CSV of every HYPOTHESES entry for
   two raters, plus the Cohen's kappa computation.

## Methodology notes for the write-up

- Sampling parameters (`temperature`, `top_p`, `top_k`) were removed on Opus 5
  and return 400. There is no temperature to hold fixed; samples vary only by
  the model's own nondeterminism. Report that, do not report a temperature.
- Refusal fallbacks are deliberately disabled. They would silently re-run a
  declined request on a different model, and the model is the independent
  variable. A refusal is recorded as a refusal.
- Effort is fixed at the API default (`high`) for every call and every model.
  Record it; do not vary it between arms.
