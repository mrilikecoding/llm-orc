# Seat probes outside the engine, 2026-12-05 to 2026-12-07 (provenance)

> These probes were run as scripts beside the engine, not as ensembles
> through the serve. They say what models can do in a seat. They are not
> a result for llm-orc and they do not set direction: the plan is in
> `docs/serving-roadmap.md` §State. Kept as a record.

What each seat of a composed edit routine can do, measured one model call
or one plan at a time, with no client and no serve. Summary and next steps
are in `docs/serving-roadmap.md` §State; this note holds the tables and how
each was produced.

Code: `spikes/seat_replay/` and `spikes/selection/` on the spike branches
(§Branches). Records and a running log:
`/Users/Shared/llm-orc-runs/2026-12-05-night-spikes/` (`LOG.md` first).
Two literature passes are beside it (`lit-hybrids.md`,
`lit-query-design.md`); their numbers were read through a summarizer and
need re-checking before anyone cites them.

## The routine

```
request
  -> prompt   (code: a map of the repository: symbols, signatures, callers, tests)
  -> plan     (planner model, call 1; it may list `needs` from a menu of code gatherers)
  -> gather   (code: callers of X, source of X, failing tests, test function names, a file, a search)
  -> plan     (planner model, call 2, only if it asked)
  -> normalize(code: expand "update every caller", fold conflicts, validate)
  -> fill     (worker model, one call per function-sized entry; literal line edits by code)
  -> splice   (code), repair verifiable imports (code)
  -> gate     (code: parse, undefined names, the project's own tests; one retry with the full error)
  -> ship or refuse
```

A plan is `{"action": "edit" | "none", "changes": [...]}`. Entry kinds:
`replace` (one function or class), `new_after`, `module_lines`,
`whole_small_file`, `insert_after_line` and `replace_line` (applied by
code), `update_callers` (expanded by code).

## Instrument

The edit battery (`benchmarks/agentic_serving/`), four seeds:

| seed | package | size | asks |
|---|---|---|---|
| A | todo list | 109 lines | a to o |
| B | invoicing | 26 files, 1,839 lines, one module of 462 | p to w |
| C | library lending | 35 files, 3,010 lines, modules of 702 and 422 | x, y, z, aa, ab, ac, ad, ae |
| D | warehouse ledger | 39 files, about 3,300 lines, modules of 694 and 433 | af to am |

B, C and D carry the same eight kinds of ask: a change and an addition in
the large module; a behavior change and a bug report that name no file; a
signature change with callers in several files; "already there"; a
feature through core, command line and README; tests for an untested
function. Each seed's oracles were attacked by an independent validator
with about 100 solutions of its own before use (B: 9 false accepts and 5
false rejects fixed; C: 6 and 3; D: 10 and 0).

Scorer changes made on the way, all seeds:
- A result that drops, breaks or empties a seed test is shipped wrong
  (the original seed tests must pass against the result; an ask declares
  the tests it replaces).
- A no-change reply is classed from a reader's recorded verdict. A text
  rule for "says it is already there" failed three independent attacks
  and is kept only as a labelled hint.

Limits of the instrument:
- D is a same-template replicate of C. Its builder was told to follow C
  as the pattern and cloned the wording and the code shape; the asks were
  reworded afterwards. It tests different code, not different kinds of
  request.
- All four seeds have now been used for diagnosis. Nothing below is
  held-out evidence except the two rows marked unseen, taken under a
  protocol written before the result.
- Rows are three executions of ONE plan per request unless said. A
  planner's two seeds differ by up to 8 of 24.

## Results

Unless said: seed B, three samples, the local 8B and 14B.

### The smallest step

Location handed over from the reference solution; one call per function.

| ask | 14B | 8B |
|---|---|---|
| p, q, r, s, v | 3 of 3 each, 2.6 to 6.6 s a call | 3 of 3 each, 1.4 to 3.4 s |
| t (16 functions) | 0 of 3 | 0 of 3 |

Whole-file output of the 462-line module had timed out at 300 s.

### Memory and the local planner

One free plan call, right file and right symbol, of 21:

| | file listing | with the map | map and test coverage |
|---|---|---|---|
| 14B | 11 | 15 | 15 |
| 8B | 7 | 8 | 3 |

With only a listing the model invents symbol names. With the map every
name is real and the errors are decisions: it changes a shared helper,
proposes renaming a function that already does the job, drops callers.

| local planner variant | result |
|---|---|
| a chain of closed questions with code between (14B) | right place 4 of 21 |
| the two-call loop, five plans a request, same model fills (14B) | 11 correct, 8 wrong, 21 refused of 40; pooled by the gate 3 of 8 right, 3 wrong |
| the same (8B) | 12 correct, 9 wrong, 19 refused of 40; pooled 3 of 8 right, 3 wrong |

### Method selection

160 requests in eight task families (three of them code), 50 methods,
labels agreed by two blind hosted labelers (both 160 of 160).

| | flat 6 | flat 12 | flat 25 | flat 50 | family then method | nearest 10 by embedding, then choose |
|---|---|---|---|---|---|---|
| 14B | 0.99 | 0.99 | 0.97 | 0.94 | 0.87 | 0.72 |
| 8B | 0.97 | 0.96 | 0.93 | 0.87 | 0.74 | 0.72 |
| 1.7B | 0.89 | 0.81 | 0.70 | 0.64 | 0.38 | |

Choosing a method inside the right family is 0.97 to 0.99; choosing the
family is the weak step. The right method is among the nearest ten by
embedding 74% of the time.

### The planner seat

Correct of 24, the 14B and the 8B filling, earlier executor (shipped
wrong in brackets):

| who plans | seed B | seed C |
|---|---|---|
| a frontier agent exploring with tools | 21 (0), 21 (3) | |
| a mid hosted model, two calls | 17 (0), 18 (0) | 13 (2), 15 (3), unseen |
| a mid hosted model, one call from the map | 12 (1), 13 (0) | |
| the smallest hosted model, one call from the map | 9 (0), 12 (1) | |

Seed D, same planner and loop, executor with three worker-level changes
that did not help: 16 (0), 15 (6).

Open-weight models through a hosted subscription (zero retention, no
training on requests), two calls, the 8B filling:

| planner | list price in, out per million tokens | seed B | seed C | both of 48 |
|---|---|---|---|---|
| hy4-flash | $0.07, $0.28 | 15 (3) | 18 (1) | 33 |
| a mid hosted model, same loop | | 18 (0) | 15 (3) | 33 |
| minimax-m3.1-flash | $0.15, $0.60 | 9 (6) | 17 (1) | 26 |
| glm-5.3-flash | $0.15, $0.50 | 15 (0) | 9 (3) | 24 |

hy4-flash, five plans a request, each executed once: seed B 23 of 40
correct and 9 wrong, pooled by the gate 5 of 8 right and 3 wrong; seed C
28 of 40 and 3 wrong, pooled 7 of 8 right and 0 wrong. Per plan 64%.

For scale, the smallest hosted model alone in a general harness: 8 of 8
asks on B and on C, 16 to 66 s an ask.

### The executor built from a replay

48 failed samples of the two kinds that failed under every planner were
rebuilt by replaying the recorded replies (48 of 48 reproduced).

| kind | causes |
|---|---|
| feature through core, command line and README | planner instruction wrong 4; planner left out what the worker must call 2; worker added constraints nobody asked for 3; the executor cut a README reply at its first inner code fence 3. The project's tests stayed green in all 12 shipped-wrong samples. |
| tests for an untested function | wrong call form 13 (the worker is not shown the function under test when the test file imports its module); wrong expected values 4 |

The frontier agent's plan passed the test-writing ask 6 of 6: it gave
exact call forms and expected values and split the work into three tests.

Executor changes made from this: take the outermost fence and refuse a
whole-file reply that drops most of the file; a `replace` reply must
define its symbol; an undefined name fails the gate with candidates;
the retry gets the full error; the worker is shown the signatures of
what it calls and the source of the function under test; seven planner
rules (a test through the command line for any new command-line
behavior; exact call forms and values in a test instruction; name what
is to be called; no constraints the request does not state; literal
line edits where the text is known).

hy4-flash plans under the new rules, the 8B filling:

| seed | correct of 24 | shipped wrong | refused |
|---|---|---|---|
| B | 19 | 1 | 4 (3 of them a plan conflict, since fixed) |
| C | 20 | 0 | 4 |
| D | 15 | 0 | 9 |

Same planner on the earlier executor: B 15 and C 18 with 4 shipped
wrong. All three seeds were seen when this ran.

### The gate

Counted over every plan-execution run in the records (712 samples):

| planner | correct | shipped wrong | refused, would have been wrong | refused, would have been correct |
|---|---|---|---|---|
| hosted or frontier, earlier executors | 346 | 42 | 171 | 1 |
| hosted, executor built from the replay | 54 | 1 | 14 | 3 |
| local | 23 | 17 | 40 | 0 |

Of 229 refusals, four were of work that would have been correct (one
worker reply with no code block; three from the plan conflict above).
Wrong ships come from two places the project's tests cannot see: a
change they do not cover, and a change that was not needed. The 42
includes a few empty plans that an earlier executor shipped as "no
change".

## What did not work

- A chain of closed questions for the local planner (worse than one
  free call: errors compound).
- Two-level method selection (worse than one flat list).
- Pooling local plans by the gate (as many wrong as right).
- A per-statement unit for signature changes (the worker, shown one
  statement, wrote a string argument as a bare name).
- Showing the test writer its file's helpers without the function under
  test.
- A text rule for judging a no-change reply.
- One planner call from a map with no source shown (about half).

## Faults found in the instrument and the harness

- A planner reply cut by its output limit (reasoning counts toward it)
  produced an empty plan, and the executor shipped "no change". Fixed:
  the caller retries larger and records a failed plan; a missing plan
  is a refusal.
- The executor kept only the final reply per entry. Fixed: both are
  kept.
- A run on battery power stops when the battery does; a closed lid
  suspends a run. The embedding model would not load while two chat
  models were held.
- The hosted subscription's API base moved; the old path answers 401
  and the stored key had expired.

## Branches

None is pushed. Each has a worktree under `.claude/worktrees/`.

| branch | holds |
|---|---|
| `spike/executor-v3` | the current routine: prompt, gather, normalize, planner caller, executor, import repair, worker evidence. Contains everything below it. |
| `spike/worker-units` | the three worker-level changes that did not help, and seed D merged in |
| `spike/schema-planner` | the earlier executor (the baseline rows above), seed C merged in |
| `spike/seat-replays` | the first spikes: plan with a map, function-sized edit, method selection, the closed-question planner |
| `spike/arch-bench-files-seat` | the files-seat serving candidates (12 to 14 of 15 on seed A, 0 of 8 on seed B) |
