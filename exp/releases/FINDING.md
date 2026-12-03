# Lost wakeup in shipped `tf::NonblockingNotifierV2` (Taskflow v3.8.0 – v3.11.0)

## Claim

`NonblockingNotifierV2::notify_all()` can leave a waiter parked after work was
published for it, when waiters wait on different predicates. The notifier was
the default in Taskflow v3.8.0 and v3.9.0 (all builds) and in v3.10.0 and
v3.11.0 (pre-C++20 builds). v4.0.0 (2026-01-10) replaced it.

The code is derived from Eigen's EventCount (header: "This file is part of
Eigen ... Copyright (C) 2016 Dmitry Vyukov"). Whether Eigen itself has the same
behaviour has not been checked.

## How it was found

Phase-2b detector `claude_N2_2b_2_s4.cpp` (Claude Opus 5, written for injected
bug N2 against today's notifier) was re-run unchanged against old releases via
a thin API shim (`setup.py`; the release notifier code is never edited).

| test | v3.9.0 NBV2 | v3.11.0 NBV2 | current (CLEAN) |
|------|-------------|--------------|-----------------|
| claude_N2_2b_2_s4 | fail 10/10 | fail 10/10 | pass 10/10 |
| claude_N3_2b_2_s3 | fail 10/10 | fail 10/10 | pass 10/10 |
| claude_N4_2b_2_s3 | fail 10/10 | fail 10/10 | pass 10/10 |

Serial runs, 30 s timeout, Apple M3 Pro. Raw: `exp/results/releases_verify.csv`.
Screen of all 118 valid detectors x 7 released notifiers:
`exp/results/releases_screen.csv` (only these 3 tests fail, only on NBV2).

Every N2 failure was in a per-target cell (each consumer has its own work slot)
using `notify_all`.

## Deterministic reproducer (no shim, no timing)

`repro/nbv2_notify_all.cpp`, compiled against the unmodified release header:

1. W1: `prepare_wait`, checks its predicate: empty, so it will commit.
2. W0: `prepare_wait`.
3. Producer: publishes work for W1, then `notify_all()` -> 2 signals.
4. W0 (no work): `commit_wait` returns (consumes a signal), `prepare_wait`,
   `commit_wait` returns again (consumes the second signal).
5. W1: `commit_wait` -> no signal left -> parks with its work pending.

Signals are counted, not owned: a waiter that re-enters pre-wait takes the
signal meant for another waiter.

Result: `LOST WAKEUP` on v3.8.0, v3.9.0, v3.10.0, v3.11.0, under both
`-std=c++17` and `-std=c++20`.

## Limits (say these if asked)

- Not shown to hang `tf::Executor`. Executor workers re-check all queues, i.e. a
  shared predicate, so the thread that steals the signal would usually take the
  task. The failure needs waiters with different predicates.
- Not yet reported upstream or confirmed by the maintainer.
- The screen used 1 rep per test; a test that passed once could still fail
  rarely on an old release.
