# Phase 2b results - Claude arm

`claude-opus-5`, effort default (high), 3 prompt templates x 11 variants x 5
samples = 165 planned, 164 collected and scored (one response truncated at 64K
output tokens twice and was dropped). Raw data: `results/tests.csv`.
Spend: $73.20 of the $200 budget.

## Headline

| Metric | Value |
|--------|-------|
| Test Compilability | **164/164 (100%)** - every extracted test compiled unedited |
| Bug Detection Rate | **10/10 real bugs** (A3 excluded as the control) |
| False Positive Rate | **35/164 (21%)** fired on unmodified code |
| Detection Latency | median round 1, p90 203, max 11,156 |
| A3 control | 3/15 tests wrongly flagged a non-bug |

## The result I did not expect

Going in I predicted the generated tests would miss A1, A2, A5 and N1 - the
memory-ordering bugs that Taskflow's own 194-case suite misses 0/20 on both
architectures. **They did not miss them.** That prediction was wrong.

Verified on `claude_A1_2b_1_s1`, 20 reps per build:

| build | result |
|-------|--------|
| CLEAN | 20/20 pass |
| A3 (non-bug control) | 20/20 pass |
| A1 | 20/20 fail |

So the detection is specific, not a flaky test that happens to fail more often
on one build. And it detects the *intended* failure mode, not an incidental
symptom:

```
DETECTED: lost wakeup: 1 of 8 threads still stuck in commit_wait 3s after the
predicate was set and notify_all() was called (num_waiters=1)
```

The N1 detector likewise reports a genuine lost wakeup - a waiter still parked
after the predicate was published and notify() had returned.

A purpose-built test that hammers the exact `prepare_wait` -> predicate-recheck
window finds what a broad general-purpose suite does not. That is the finding.

## Per-bug detector validity

"Valid detector" = detected the bug **and** stayed silent on CLEAN. Tests that
fire on correct code are counted as false positives and excluded, whatever they
do on the variant.

| bug | tests | fp on CLEAN | valid detectors | rate |
|-----|-------|-------------|-----------------|------|
| A1  | 15 | 5 | 8  | 53% |
| A2  | 13 | 3 | 3  | 23% |
| A3  | 15 | 3 | 0  | control - correctly 0 |
| A4  | 16 | 0 | 11 | 69% |
| A5  | 15 | 7 | 5  | 33% |
| N1  | 15 | 1 | 4  | 27% |
| N2  | 15 | 3 | 9  | 60% |
| N3  | 15 | 4 | 3  | 20% |
| N4  | 15 | 3 | 12 | 80% |
| N4b | 15 | 1 | 13 | 87% |
| N5  | 15 | 5 | 6  | 40% |

**100% detection is a per-bug figure, not a per-test one.** Every bug was caught
by at least one sample, but for the hard bugs only a fifth to a half of samples
produced a valid detector (A2 23%, N3 20%, N1 27%). The flow works because
5 samples are drawn and filtered against CLEAN - report it that way. A single
sample would have missed several bugs.

## What the 21% false-positive rate is made of

Most false positives are tests that hang on correct code - `livelock` or
`deadlock` on CLEAN rather than a wrong assertion. The generated tests tend to
impose their own timeouts and treat any slow round as a bug, which is exactly
the failure mode the A3 control was designed to catch. A5 is the worst case at
7/15 firing on clean code.

This makes the CLEAN gate load-bearing. Without it the headline would be
"10/10 bugs found" while a fifth of the tests were broken.

## Caveats

- One model, one architecture (arm64). No cross-model comparison is funded.
- 5 reps at 15s per arm, not 10 at 30s, to keep 164 evaluations tractable.
  Detection is nearly always 5/5 or 0/5, but marginal cases could be missed.
- Detection is defined as >=1 non-pass rep in 5. `claude_A2_2b_1_s2` detected
  2/5 and `claude_A1_2b_3_s3` 4/5 - genuinely marginal, kept as detections.
- Phase 2c refinement has not been run. These are first-attempt results.
