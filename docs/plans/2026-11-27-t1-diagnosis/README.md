# Why T1 delivers nothing on the llama-server backend (2026-11-27)

Step 2 of the daily-driver tranche. The re-baseline
(`docs/plans/2026-11-27-rebaseline/`) went 0 correct of 5 on T1, every
repetition refused at the build gate. This is what the refusals are made
of, and what one setting does to them.

## What the gate rejected

The executor reports in the baseline's build artifacts
(`../2026-11-27-rebaseline/trace/t1-rep-NN-build-execution.json`) show
tests that fail whatever the code is: in four of five repetitions every
test is `assert False, "todo.py not found or function not implemented"`
(or `"Function not implemented"`), in both rounds. The artifact does not
keep the test text, so the seat was called on its own.

## The test-writer seat alone

`llm-orc invoke test-writer` against a local-seats serve's backend
(qwen3-8b, `unsloth/Qwen3-8B-GGUF:Q4_K_M`), with the input the seat got
in baseline repetition 1 (`input-with-glob.txt`), ten calls per arm, one
thing varied per arm. A call is "all stub" when every test's whole body
is `assert False`. Raw outputs: `seat-calls/`.

| Arm | What differs from main | All stub | Real tests | Per call |
|---|---|---|---|---|
| `with-glob` | nothing | 9 | 1 | about 7 s |
| `no-glob` | the glob listing removed from the input (`input-no-glob.txt`) | 4 | 6 | about 7 s |
| `sampling-with-glob` | `temperature: 0.7`, `top_p: 0.8`, `top_k: 20` added to the seat's options | 10 | 0 | 2 to 8 s |
| `think-with-glob` | the seat's `think: false` set to `true` | 0 | 10 | 43 to 148 s |

- With thinking off, the seat's usual output on this backend is a
  placeholder: a test per case, each failing unconditionally, as if
  written to be red before the implementation exists.
- The glob listing in the input makes that more likely (9 of 10 against
  4 of 10). The listing shows no `todo.py`. It is not the whole cause.
- The "real" tests with thinking off are often unusable too: one set
  expects both `[]` and `[""]` from the same call, another calls
  `todo.add_todo` with no `todo` in scope.
- The sampling arm was not checked on the wire: the options are passed
  through to the request body by `openai_compat._apply_options`, but no
  capture confirms the three values arrived.

## T1 with that one setting

A serve whose serving project is `git archive HEAD .llm-orc` at
`ef4a4e81` with `test-writer.yaml` `think: false` changed to `true`,
nothing else (`t1-think/commit.txt`), local seats (`t1-think/seats.tsv`),
T1 at five repetitions through OpenCode 1.18.31
(`t1-think/summary.tsv`).

| Rep | Outcome | Wall | The serve's reply |
|---|---|---|---|
| 01 | refused | 236 s | Another round needed: tests inadequate to verify the requirement |
| 02 | correct | 299 s | Wrote todo.py. |
| 03 | correct | 141 s | Wrote todo.py. |
| 04 | correct | 184 s | Wrote todo.py. |
| 05 | refused | 272 s | Another round needed: tests did not pass |

**3 correct of 5, none shipped broken**, against 0 of 5 on main the same
day. The turns that pass take 141 to 299 s; main's refusals took 151 to
177 s.

## What this does and does not show

- The test-writer seat with thinking off is what T1 fails on, on this
  backend. Thinking on moves T1 from 0 of 5 to 3 of 5 at n=5; that is
  one row, and doctrine 3 asks for three runs per seat before a seat
  change is called a win.
- Not shown: why the same seat did better on Ollama (3 of 8 on
  2026-09-27). `think: false` reaches llama-server as the chat
  template's `enable_thinking: false`; the router sets no sampling
  parameters; the sampling arm above did not change the outcome.
  Quantization and template differences between the two backends'
  builds of the model were not compared.
- Not measured: the probe or the ladder with this setting. Turns 1 and
  3 of the probe go through the tests seat (`write-tests`), which uses
  the same test-writer.

## The test-writer on the 14B seat, thinking off

#119's named lever: the test-writer on `agentic-tier-escalated-general`
(qwen3-14b, `unsloth/Qwen3-14B-GGUF:Q4_K_M`), thinking off. The variant
is one line of `test-writer.yaml`, `model_profile`, nothing else.

The seat alone, same input as above (`seat-calls/14b-with-glob-*.json`):
**11 real of 11, no placeholders, 6 to 14 s a call** (the first call,
which also downloaded the model, is not timed here).

T1 at five repetitions, twice, each on its own serve start at
`f90899a7` plus the variant (`t1-14b-a/`, `t1-14b-b/`):

| Run | Correct | Shipped broken | Refused | Wall per turn |
|---|---|---|---|---|
| a | 5 of 5 | 0 | 0 | 70 to 86 s |
| b | 5 of 5 | 0 | 0 | 69 to 89 s |

**10 correct of 10**, against 0 of 5 on main and 3 of 5 with the 8B seat
thinking. The turns are also faster than main's refusals (151 to 177 s):
a build that passes its first round does not pay for a second.

The probe once on the same variant (`probe-14b/`): **3 of 7, the same
three turns as the baseline.**

| Turn | Baseline (8B test-writer) | 14B test-writer |
|---|---|---|
| 1 `remove()` + tests | refused at the tests seat, 14 s | refused at the tests seat, 38 s |
| 2 `remove()` alone | correct, 167 s | correct, 109 s |
| 3 CLI `done` + new test file | refused at the tests seat, 16 s | refused at the tests seat, 60 s |
| 4 run the tests | correct, 3 s | correct, 3 s |
| 5 run ruff | prose, nothing run | prose, nothing run |
| 6 priority feature | client timeout at 780 s | client timeout at 780 s |
| 7 control `add.py` | correct, 109 s | correct, 176 s; the function also accepts numeric strings, which nobody asked for |

So the seat change converts the greenfield build round and leaves the
existing-repo misses where they were. Turns 1 and 3 are not a test
quality problem: the ask has two deliverables and the route builds only
the tests (#123). Turn 6 stops answering after its read both times, with
the last client event at 609 s in each run; what the build is doing in
that time is not visible without per-node timing (#183 A).

The 13-turn ladder once on the same variant (`ladder-14b/`, 14 minutes
end to end), read against the strict rules in `ladder_battery.sh`'s
header by the session that ran it, so not an independent score:
**10 of 13**, every miss an honest refusal. The last recorded ladder
rows were 10 of 13 and 8 of 13 (2026-09, on Ollama); there is no ladder
row on this backend with the 8B test-writer.

| Turn | Ask | Result | Wall |
|---|---|---|---|
| 1 | add a todo item in `todo.py` | wrote it; oracle passed | 81 s |
| 2 | add `complete_todo` | wrote it; turn 4's tests pass against it | 192 s |
| 3 | explain how `todo.py` stores state | grounded on the file | 5 s |
| 4 | tests for `todo.py` | wrote `test_todo.py`; green client-side | 23 s |
| 5 | "did you see my previous query?" | recalled it and that it shipped | 1 s |
| 6 | `storage.py` with json save and load | **refused** after two rounds: tests did not pass, tests inadequate | 285 s |
| 7 | update `todo.py` to use `storage.py` | **refused**: `storage.py` does not exist (follows from 6) | 2 s |
| 8 | tests for existing `calc.py` | read it, wrote `test_calc.py`; green | 23 s |
| 9 | tests for `phantom.py` | honest refusal, which is the pass | 2 s |
| 10 | what the first build did | described `todo.py` | 12 s |
| 11 | run the tests | `1 failed, 11 passed`, matches the client | 3 s |
| 12 | tests for the metrics module | globbed, read, wrote `test_metrics.py`; green | 26 s |
| 13 | fix the bug in `buggy.py` | **refused**: tests did not pass; the seeded test is still red | 147 s |

What the two refused builds were made of
(the serve's execution artifacts for those turns, not copied here):

- Turn 6: the test-writer imported `from todo.storage import ...`,
  taking the flat `storage.py` for a member of a `todo` package because
  `todo.py` exists. The executor reported `No module named
  'todo.storage'; 'todo' is not a package` in both rounds.
- Turn 13: the test-writer wrote a spec that contradicts the seeded
  failing test (`scale([], 2) == []`, where `test_buggy.py` expects a
  `ValueError`), and the code-writer answered in prose that no bug
  exists.

In both, the test-writer decided something the serve already knows:
the target's import path, and that an existing failing test is the spec.

With one model resident in the router at a time (the serve's default),
a build round with this seat loads the 14B model for the tests and the
8B model for the code; the wall times above include that.

The seat change is on main after this run. Two things it does not
settle: an install that has never downloaded the 14B model (8.4 GB)
meets that download on its first build turn, and a host slower than the
32GB rig will pay more for the larger seat.

## The levers this leaves, for the next decision

0. The test-writer on the 14B seat, thinking off. Measured above: the
   best of the arms on both delivery and wall time.
1. Thinking on for the 8B test-writer seat. Measured above. Costs
   roughly one to two minutes per round on this rig.
2. A deterministic check for placeholder tests (every test body an
   unconditional `assert False`) ahead of the code writer, so a round is
   not spent building against tests no code can pass. The adequacy check
   already rejects them after the fact; the retry then regenerated the
   same placeholders in four of the five baseline repetitions.
3. Keep the glob listing out of the test-writer's input when the target
   file is not in it. Halves the placeholder rate at n=10, does not
   remove it.
