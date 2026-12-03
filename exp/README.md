# Notifier fault-injection experiment

Phase 1 of the LLM-assisted concurrency bug detection study: a controlled set
of injected bugs in Taskflow's two notifiers, plus the harness used to check
that each one is actually live and to measure how hard it is to see.

`BUG_SPEC.md` is the ground truth. Read it first — it also records four places
where the design PDF did not match the source.

## Layout

```
bugs/        one unified diff per bug (the ground truth artifacts)
bin/         scripts, described below
variants/    generated include trees, one per bug (gitignored)
build/       compiled binaries (gitignored)
results/     calibration CSVs, manifest, scored tests
tests/       test programs: generated tests plus a few harness checks
prompts/     Phase 2 templates; generated/ holds the built prompts
responses/   model replies, one file per (model, template, variant, sample)
releases/    NonblockingNotifierV2 finding: release sweep, verify, repro
archive/     superseded notes and runs of models not used in the study
```

`taskflow/` at the repo root is never modified. Each variant is a throwaway
copy of the header tree with one patch applied, so any run is reproducible from
a bug ID alone.

## Scripts

| Script | What it does |
|--------|--------------|
| `make_patches.py` | Regenerates `bugs/*.patch` from the mutation spec. Aborts if the source moved or a patch would change nothing. |
| `mutate.sh` | `./mutate.sh CLEAN A1 N5` — materializes variant trees. Refuses to emit one if a marker comment leaked into the source. |
| `build.sh` | `./build.sh A1 test.cpp out [arm64\|x86_64] [tsan]` — compiles a test against a variant. Keeps assertions on. |
| `run.py` | `./run.py <reps> <timeout> <cmd...>` — runs a binary N times, classifies each run as pass / fail / assert / livelock / deadlock / crash, exits 1 if the bug appeared. |
| `calibrate.sh` | Builds Taskflow's own notifier suite against every variant and records which bugs it catches. |
| `tsan_baseline.sh` | ThreadSanitizer control. **Reports 0 on everything here, but the instrument is broken on this host** — see BUG_SPEC.md. |
| `make_prompt.py` | Assembles a Phase 2 prompt from a template plus the source the model may see. Refuses to run on a blinding leak; records sha256 of prompt and source. |
| `extract_test.py` | Pulls the single fenced cpp block out of a model response. Zero or several blocks exits 1 and counts against Test Compilability. |
| `eval_test.sh` | Compiles a generated test against a variant and against CLEAN, runs both, writes a row to `results/tests.csv`. |
| `gen_all_prompts.sh` | Generates every Phase 2a/2b prompt and the run manifest. |
| `check_blinding.sh` | Asserts a patched prompt differs from the clean one only inside the code fence. |
| `run_models.py` | Walks the manifest and collects responses. Resumable. |
| `refine.py` | Phase 2c. `prepare` builds a refinement prompt for every test that missed its bug; `eval` scores the revised tests as `<test>_r1`. |
| `score.py` | Rolls `results/tests.csv` into the Phase 3 metric table. |

## Phase 2 loop

```
# 2a - reasoning on clean source, once per notifier
./bin/make_prompt.py 2a_1 CLEAN AtomicNotifier --meta meta.json > prompt.txt

# 2b - one bug at a time
./bin/make_prompt.py 2b_2 A2 AtomicNotifier > prompt.txt
#   ... send prompt.txt to the model, save the reply as response.md ...
./bin/extract_test.py response.md tests/gpt_A2_2b2.cpp
./bin/eval_test.sh tests/gpt_A2_2b2.cpp A2

# 2c - only for tests that did not detect
./bin/make_prompt.py 2c_1 A2 AtomicNotifier \
    --test tests/gpt_A2_2b2.cpp --output run.log > prompt.txt
```

`eval_test.sh` always runs the test against CLEAN as well as the variant. A
test that fires on CLEAN is not a detector whatever it does on the buggy build,
so it is scored as a false positive and dropped from Bug Detection Rate.

## Getting started

```
python3 bin/make_patches.py
./bin/mutate.sh CLEAN A1 A2 A3 A4 A5 N1 N2 N3 N4 N4b N5
./bin/calibrate.sh arm64 5
```

Results land in `results/calibration_arm64.csv`.

## Three things that will bite you

**Assertions.** A4 and N4b only show up as `assert()` failures in the notifier
destructors. Never pass `-DNDEBUG`, and don't build through Taskflow's CMake
Release preset, which defines it. `build.sh` already handles this.

**Livelock vs deadlock.** `run.py` tells them apart by sampling the process CPU
time across a one-second window while it is hung. Note this deliberately does
*not* use `getrusage(RUSAGE_CHILDREN)` — that only counts children which have
already been reaped, so it reads zero for a process that is still stuck and
labels every livelock a deadlock. It shells out to `ps` instead.

Even fixed, this only tells you about the process as a whole. Every hanging
variant here reads as `livelock`, N5 included, because the doctest harness
keeps other threads spinning on barrier loops even when one waiter is genuinely
parked. Treat the two labels as "hung, burning CPU" vs "hung, idle", not as a
claim about which bug it is.

**Unkillable processes.** A test whose threads are parked in
`std::atomic::wait` (which becomes `__ulock_wait`) can survive `SIGKILL` and sit
in an uninterruptible exiting state — `ps` shows `UE`. They never clear; I have
some 35+ minutes old. They sit at 0% CPU so they do not steal cores, but they
accumulate until reboot.

This is why `run.py` writes child output to temp files rather than pipes. With
pipes, `communicate()` waits for EOF on a write end that a wedged process never
closes, and the harness blocks forever — it ate 29 minutes on the x86_64 A4 run
before I noticed. `run.py` now bounds the post-kill wait, reports the outcome as
`unkillable`, and warns on stderr with the pids.

A4 is the main offender, and its behaviour depends on the test filter: with the
default quick subset on arm64 it reaches the destructor assert and exits
cleanly, but with `-tc='*.8threads'` alone it parks and wedges. Under Rosetta it
wedges even with the default subset. Expect LLM-generated tests to hit this too
whenever they park threads and then time out — check `ps -Ao stat,command | grep
ref_` between batches.

**Orphaned test processes.** The hanging variants spin, so if a run is killed
without cleaning up its child, that child keeps burning a core forever and
quietly contaminates every measurement afterwards. This bit me once already —
a crash in `run.py` left five spinning processes behind and drove the load
average to 55, which invalidated a whole calibration pass. `run.py` now kills
the process group in a `finally`, but if you interrupt a batch by other means,
check with `pgrep -fl exp/build/ref_` and confirm `uptime` is sane before
trusting any numbers.

## Architecture arm

The host is arm64. For the TSO side, build with `x86_64`: Rosetta 2 runs those
binaries with the M-series total-store-order mode on. That control is
**validated** — see BUG_SPEC.md and `results/litmus.csv`.

Use the message-passing litmus test, not store-buffer, to check it.
`tests/litmus.cpp` runs both. Store-buffer reordering is allowed on x86 TSO
too, so it cannot discriminate; message passing is forbidden on x86 and shows
the difference cleanly (arm64 13/15 runs, x86_64 0/15).

The consequence for this study: A1, A5 and N1 are store-buffer shaped, so they
are broken on x86 as well as ARM, and the x86_64 calibration confirms detection
is identical on both. Do not describe them as ARM-only.

## Batch driver

```
# 1. put your model commands in exp/models.txt (one per line, {PROMPT} is the file)
# 2. generate every prompt and the run manifest
./bin/gen_all_prompts.sh 5
./bin/check_blinding.sh          # asserts patched prompts are indistinguishable

# 3. collect responses (resumable - re-run after any interruption)
./bin/run_models.py --phase 2a
./bin/run_models.py --phase 2b

# 4. score the generated tests
./bin/extract_test.py responses/<model>/2b_1/A2/1.md tests/<model>_A2_2b1.cpp
./bin/eval_test.sh tests/<model>_A2_2b1.cpp A2
./bin/score.py
```

`run_models.py` treats a run as done when its response file exists and is
non-empty, so there is no state file to fall out of sync. An empty reply is
logged and left pending rather than written as a zero-byte file.

Counts with 5 samples and 3 models: 41 unique prompts, 615 planned calls
(120 for Phase 2a, 495 for Phase 2b). Phase 2c is only run for tests that
failed to detect, so its volume depends on results.

## Cost

Measured on two real `claude-opus-5` calls: ~2.5-3K input tokens, **~28K output
tokens each**. Output dominates because adaptive thinking is billed as output.
At $5/$25 per MTok that is about **$0.70 per call**.

| samples | models | calls | approx cost |
|---------|--------|-------|-------------|
| 5 | 3 | 615 | ~$444 |
| 3 | 3 | 369 | ~$267 |
| 1 | 1 |  41 | ~$30 |

Levers, in order of what they cost you scientifically:

- `--effort low` or `medium` on `call_claude.py` cuts thinking tokens sharply.
  Fix it for the whole study and report it; do not vary it between models.
- Fewer samples. 3 still gives a spread; 1 gives no variance estimate.
- Batch API is 50% cheaper but replies are not interactive.

Note on methodology: sampling parameters (`temperature`, `top_p`, `top_k`) were
removed on Opus 5 and return 400. There is no temperature to hold fixed - the
samples vary only by the model's own nondeterminism. Say that in the methods
section rather than reporting a temperature.
