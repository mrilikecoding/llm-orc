# Serving roadmap: State handoff block, frozen 2026-12-07

Verbatim copy of `docs/serving-roadmap.md` §State from its heading to the
start of "Standing directives", as it stood on 2026-12-07 before the
rewrite. Provenance, not the plan. Parts of it describe probes run as
scripts beside the engine; those are facts about models in seats, not
results for llm-orc, and they set no direction.

## State (2026-12-05)

**Ranked index:** the GitHub project "llm-orc kanban"
(https://github.com/users/mrilikecoding/projects/2). THIS DOCUMENT
GOVERNS; the board is its index. Moving a card to Done closes its issue
(a board automation), so a card goes to Done when the work is pushed,
and sits at "In review" while it is merged only locally. Pushing is
gated per push.

**Archives.** The State section as it stood before this rewrite
(2026-12-02 to 2026-12-04: the memo and the turn nonce, the ruff
targets seat, the outcomes instrument, the redraw experiment, the edit
battery and its review rounds, the comparator and bare-model arms, the
multi-file replay, two parked route fixes) is frozen verbatim in
`docs/serving-roadmap-archive-2026-12-04.md`. Earlier ones:
`-2026-12-02.md` (2026-11-25 to 2026-12-02) and `-2026-11-25.md`. Read
an archive when a plan note or an issue cites a row from it; do not
read it on entry.

### HANDOFF: read this first

**State.** Nothing is running. No serve is up, ports 8765 and 8080 are
free. `main` is ahead of `origin/main` by the commits since `eda8471b`
(check `git status -sb`; pushing is the practitioner's go). One
worktree exists, `.claude/worktrees/arch-bench` (branch
`spike/arch-bench-files-seat`, `7332ba45`): the first bench candidate,
run twice on the battery (rows below). v0.30.0 is released and deployed;
main carries a lot beyond it and no release is cut (the practitioner
moved releases to milestones; v0.31.0 was to follow the next battery
result).

**The direction (practitioner, 2026-12-04). This changed how the work
is run; do not fall back into tuning one failure.**
- "We're nowhere near parity yet", so move coarsely: explore cognitive
  architectures "in the KB-AI sense", targeted models for specific
  tasks, and the orchestration around them, "to figure out a
  generalizable architecture". That "gives us more information than
  really fine-tuning one specific failure mode."
- What the work is for, in his words: a task "decomposed into a
  combination of probabilistic LLM calls and deterministic other
  calls", bounded and human-centered, on local models. "I'm never
  going to accomplish replacing" a frontier lab's model; "what I can do
  is take the reins on my own local processes." Setting an agent loose
  on a goal stays "in the category of a North Star, but we cannot get
  there unless we're able to sufficiently decompose tasks." The crux:
  "an ensemble that is capable of creating other ensembles." It is "the
  90s version of AI" with language models where the knowledge was
  missing.
- Comparators stay rough until the serve is close: rows from subagents
  on the hosted subscription need no separate go; paid API runs keep
  their gate.
- "LLM Orchestra as an architecture is actually quite simple", so
  iterate for experimental power: an architecture is a serving project
  directory (a YAML shape and a few scripts), served as is, one battery
  run each.

**Methods and orientation from the session, where each now lives.**
- What the work is for and the pace: §North star, "Orientation".
- The rules this session paid for: §Doctrine 12 to 17, and "How the
  work is run" and "Working rules paid for" below.
- The candidate architectures, the classical structures behind them,
  the reading of the literature and its sources:
  `docs/plans/2026-12-04-architecture-candidates/README.md`.
- The measured case for the levers and against them (a research pass
  on 2026-12-02, in the 2026-12-04 archive under the measurement
  track): sampling through an execution verifier scales; small staged
  pipelines of specialist models reach about half of a hard issue
  benchmark; small models degrade fastest over long runs and err more
  with their own errors in context; mixing weak models hurts; tests
  written after faulty code catch fewer faults; nothing compares a
  composed small-model system with a frontier model in a harness over
  many turns of repository work. The published small-model systems got
  there with a model tuned per stage; every seat here is a general
  model.
- A cache and a memo are different things (the memo keeps one turn
  consistent and dies with it; a cache reuses results across runs and
  needs the purity rules on #161); the search loop's needs are in
  `docs/plans/2026-12-02-model-node-memo/README.md`.
- The long-horizon axis has had no work. Read and not tried: a
  checkpointing harness on the client side (Pi Durable) could supply
  crash survival, background work and waiting while the serve stays a
  next-action function over the record.

**Where the serve stands (edit battery, 15 independent single-turn
asks on a small existing repository, hidden tests;
`benchmarks/agentic_serving/edit_battery.sh`, about 50 minutes a
run):**

| arm | right | shipped wrong | timed out | refused or no change | an ask takes |
|---|---|---|---|---|---|
| the serve, main `4c5da80b`, three runs | 7, 7, 7 | 0, 1, 1 | 0 | 8, 7, 7 | about 2 min where it passes |
| the serve, main `cbe44c8f`, one run (control) | 8 | 1 | 0 | 6 | the same |
| 8B bare in the client | 5 | 8 | 2 | 0 | 2.5 to 7.5 min |
| 14B bare in the client | 6 | 6 | 2 | 1 | 4 to 7 min |
| the files-seat candidate, `7332ba45`, two runs | 12, 13 | 0, 0 | 0 | 3, 2 | 15 s to 2 min; a whole run takes 15 min |
| files-seat with a test redraw, `b3ab15b1`, one run | 13 | 0 | 0 | 2 | the same |
| files-seat with the 8B in the edit seats, `ff194c55`, one run | 14 | 0 | 0 | 1 | 20 to 70 s; a whole run takes 11 min |
| hosted, smallest model | 15 | 0 | 0 | 0 | 11 to 35 s |
| hosted, largest model | 15 | 0 | 0 | 0 | 10 to 42 s |

- The serve passes every edit inside one Python file and fails the
  same kinds every run: a fix where the ask names a failing test, a
  change across two or three files, a README edit, a `pyproject.toml`
  edit, "already there". The CLI command passed in the control run and
  failed in the three before it.
- The rename with its callers and tests is the one wrong ship. Since
  `c6d3830b` it is written with a notice; live in the control run:
  "tests/test_storage.py::test_complete_marks_done passes on the file
  as it is and fails with this change."
- Bare, the same models write something and say it is done, and it is
  wrong 40 to 55 percent of the time; the 8B's timeouts are 20 and 23
  edits of one file. So the gate is what the serve adds, and it is
  also two to four times faster. What the bare models have and the
  serve lacks is reach (between them: the README edit, "already there",
  the rename).
- Both ends of the hosted family clear the battery, so the serve's
  misses are kinds of ask it has no route for, not asks that need a
  large model. On the multi-file asks the local code-writer had already
  written one correct labelled block per file and the serve's
  extraction joined them
  (`docs/plans/2026-12-03-multi-file-round/README.md`).
- The files-seat candidate (same 14B, a different shape) passes the
  kinds main has no route for: the fix that names a failing test, the
  README edit, the `pyproject.toml` edit, "already there", the changes
  across two to four files, and the rename with its tests. It refuses
  the behavior change to `add` (which main passes) and the CLI command
  in both runs, and the method plus CLI command in the first.
- Every one of the first run's three refusals was a correct edit
  refused by a wrong generated test (replayed: each recorded edit
  passes the hidden test and the repository's suite, on the first
  attempt and on the retry). The generated tests called the function
  bare where the ask requires it to raise, left out an import, and put
  a CLI option after the subcommand. The retry re-asks the edit seats
  and never the test seat, so it cannot recover. The second run's two
  refusals name generated tests again and were not replayed.
- A sibling candidate, `spikes/arch_bench/files_seat_redraw/`, redraws
  the generated test on the retry when only that test failed. One run:
  the redraw ran twice, recovered the CLI command and failed again on
  the behavior change to `add` (the redrawn test was wrong too). Its
  other refusal was an edit that did not parse, twice, which the gate
  is for. 13 against 12 and 13 is inside the noise; the test seat is
  the weak part of this shape and a second draw from the same model
  converts about half. Not pursued further.
- Main writes code with three 8B calls and the candidate with one 14B
  call per file, so seat size was a possible cause. A copy with the 8B
  in the edit and retry seats (`spikes/arch_bench/files_seat_8b/`;
  locate, plan and the generated test stay on the 14B) was right on 14
  with no wrong ship; its one refusal was a test file that did not
  parse. One run. The shape accounts for the gain, not the larger
  edit seat.
- So in the first run the edit seats wrote 15 of 15 correct changes,
  and this battery can no longer tell a gated shape from an ungated
  one built on them: a variant with no generated test would score 15
  here. The gate's worth in this shape needs asks the edit seats get
  wrong.
- Records: `/Users/Shared/llm-orc-runs/2026-12-03-edit-battery/`,
  `2026-12-04-edit-battery-comparator/`, `2026-12-04-raw-local-arms/`,
  `2026-12-04-arch-bench/` (the control run, the runners, and the
  candidate's runs `run-files-seat-1` and `run-files-seat-2`).

**The held-out seed (2026-12-05).** Seed B is a 26-file invoicing
package (1,839 lines, one module of 462, 63 tests) with eight asks, p to
w: a change and an addition in the large module, a behavior change and a
bug report that name no file, a signature change with callers in four
files, "already there" with no file named, a feature through core, CLI
and README, and tests for an untested function. Written by an agent
that had not seen the candidate; oracles attacked twice by a validator
with 98 solutions of its own (9 false accepts and 5 false rejects found
and fixed). One run each:

| arm on asks p to w | right | shipped wrong | refused or no answer | whole run |
|---|---|---|---|---|
| the serve, main | 0 | 1 | 7 | 43 min |
| the files-seat candidate, 14B | 0 | 0 | 8 | 65 min |
| hosted, smallest model | 8 (one read by hand) | 0 | 0 | under 4 min |

- The candidate's 12 to 14 of 15 was fitted to a 109-line repository.
  Three things break on a real package, in order of weight:
  1. The edit and plan seats are wrong. A replay scored the recorded
     edits on the whole repository: of the four asks where the seats
     answered, one edit was correct (the bug by symptom); the rounding
     change went into a shared helper and broke two existing tests; the
     CLI option missed `cli.py`; the new test asserted values the code
     does not return. On seed A the same seats were 15 of 15.
  2. Whole-file output. A 462-line file does not come back inside the
     seat's 300 seconds, on the first attempt or the retry; six files
     at once all timed out.
  3. The gate runs on the files that were read. A test that imports an
     unread module is a collection error, so every answered ask was
     refused, the correct one included.
  The closed-form locate and plan seats did get every ask past the
  plan, the two that name no file included.
- Main fails differently: its code-writer returned the large module
  with 52 definitions missing (caught by its own check), it wrote the
  signature change to one file and shipped it with the existing-tests
  notice, and it refused "already there" as "no file in the workspace
  matches this ask".
- Seed B holds asks the edit seat gets wrong, so a gate now has
  something to catch (entry 13's open question can be measured here).
- Scorer changes that came with the seed, both seeds: a result that
  drops or breaks a seed test is shipped wrong; the "already there"
  reply rule says yes only when the reply names the existing identifier
  as code and holds no failure or promise wording, and prints any other
  no-change reply in full to be read. The five recorded seed A runs
  score the same under it.
- Records: `2026-12-04-arch-bench/run-files-seat-B-1`,
  `run-control-B-1`; `2026-12-05-seed-b-comparator/`.

**Spikes of 2026-12-05 to 06: where a request fails, one seat at a time.**
The practitioner restated the goal (compose small local models to do
what a frontier-class model does, by procedure and memory steering
targeted models, across task levels from meta to minute, not limited
to code) and opened hosted models for bootstrapping. The spikes ran at
the level of one model call or one plan, with no client and no serve
(`spikes/seat_replay/` on the spike branches; records and a running
log in `/Users/Shared/llm-orc-runs/2026-12-05-night-spikes/LOG.md`;
two literature passes beside it). Seed B unless said; three samples.

What each seat can do:
- **The smallest step is fine.** Handed one function and one
  instruction, the 8B and the 14B write the correct change in 2 to 7
  seconds, 3 of 3 on five of six asks. Whole-file output had timed out
  at 300 s.
- **Memory grounds the planner and does not fix its judgment.** With a
  code-built map (symbols, callers, tests) the 14B stops inventing
  names: right place 11 to 15 of 21. It still changes a shared helper,
  proposes renaming a function that already does the job, and drops
  callers. The 8B gains nothing from the map.
- **Choosing a method is a small-model job.** 160 requests over eight
  task families (three of them code), 50 methods: the 14B picks the
  right one from a flat list of 50 at 0.94, the 8B at 0.87, in about a
  second. Two levels (family, then method) were WORSE (0.87 and 0.74):
  the abstract level is the hard choice. An embedding pre-filter hurts
  (the right method is in the nearest ten 74% of the time). Both
  hosted models score 160 of 160.
- **The planner is the seat no local arm fills.** Plans executed by
  the local model one function-sized entry at a time, code splicing,
  the project's own tests as gate with one retry (correct of 24, 14B
  and 8B):

| who plans | seed B | unseen seed C |
|---|---|---|
| a frontier agent exploring with tools | 21, 21 | |
| a mid hosted model, two calls (it asks for evidence, code gathers) | 17, 18 | 13, 15 |
| a mid hosted model, one call from the map | 12, 13 | |
| the smallest hosted model, one call from the map | 9, 12 | |
| the local model, same two-call loop, five plans (pooled by the gate) | 3 of 8 asks right, 3 wrong | |
| the local model, a chain of closed questions | right place 4 of 21 (14B) | |
| for scale: the smallest hosted model alone in a free loop | 8 of 8 asks | 8 of 8 asks |

- **The gate is honest.** Over these runs it refused about 90 samples
  and all but one would have shipped wrong. Wrong ships come where the
  project's tests do not cover the change, and from an unneeded change
  the tests cannot see.
- **Every planner failure that was fixed was fixed in the evidence**:
  test function names, untruncated callers, which tests fail now, the
  source of what is to change. A planner given a `needs` field and a
  menu of code gatherers asks for these itself.

What it means:
- A hosted planner seat works as a mechanism and not yet as an
  economy: at this task size the smallest hosted model does the whole
  job, right, for about the tokens the planner's two calls cost.
- Development seeds overstate. 21 of 24 on the seed the plans were
  developed on is 13 to 15 of 24 on an unseen one. A fourth seed built
  "on the pattern of" the third came out a clone of it (wording and
  code shape): authored seeds converge. The next held-out set should
  be requests from a real repository's history.
- Three worker-level fixes (imports added by code, a test writer shown
  the test file's helpers, a signature change edited per call
  statement) did NOT help on the development seed (14 and 16 against
  17 and 18): new tests still assert wrong values, and the
  per-statement unit lost context. Their run on the fourth seed is
  recorded in the log.
- A second task class is engaged: the search session's research map.
  There a pool of varied plans beats one good plan (0.2 to 0.5),
  because its check is cheap; its first plan sees only the topic
  string. Three arms are proposed on its scorer.

**Start here.**
1. The planner seat. Both cheap local routes are negative at 8B and
   14B. Open: a mid-size open model in the seat (will not run on the
   rig; the practitioner allows a bounded OpenCode Go run: state the
   call count first), and a planner trained on logged hosted plans
   (training on this machine not yet looked at).
2. Hosted share. Local first and hosted only on a failed check is
   untested and is what would make the hosted seat cheap.
3. The weakest unit is a new test: a small model cannot work out
   expected values. Untried: code runs the function and supplies them.
4. The instrument. Three seeds are merged or on branches
   (`feat/edit-battery-seed-c`, `-seed-d`, not merged, full suite not
   run on them): a no-change reply is scored from a reader's verdict;
   the original seed tests must pass against a result. Take the next
   held-out requests from a real repository.
5. Rig notes: a run on battery power dies with the battery (a night
   was lost at 1%); a closed lid suspends a run; one model server at a
   time, and the embedding model would not load while two chat models
   were held.
6. Not yet: merging any spike, the composer (#130). The selection
   result says its method-choice step is within a local model's reach.

**Paused, do not resume without the bench's result:** the multi-file
slice inside the current round (design and replay in
`docs/plans/2026-12-03-multi-file-round/`); a closed-form seat for a
fix ask that names a test; a closed-form seat for "already there"; the
fix chain as a shape with write effects; the seat bake-off inside the
current round.

**Parked branches, each with its plan note, none merged:**
`fix/already-there-and-test-target` (both halves read the ask's
meaning with rules; review rejected one and blocked the other),
`spike/multi-file-replay`, `spike/retry-redraw` (a clean redraw in
place of the second round: measured, not built), and the earlier
`feat/build-drop-step`, `feat/retry-regenerates-tests`,
`feat/exit-stderr-in-report`, `spike/client-effect-node`,
`spike/engine-2`, `spike/outcomes-graph`, `spike/edit-shapes`.

**On main since v0.30.0, not released:** the memo for model nodes and
the turn nonce in effect call ids
(`docs/plans/2026-12-02-model-node-memo/`); the ruff targets seat (a
ruff ask's path is honored); a reply with no content fails the seat; a
suspended child run keeps its node results in the record; the outcomes
instrument (`benchmarks/agentic_serving/outcomes.py`, with `rates
--since`); the edit battery and its scorer; an accepted edit says which
existing test it breaks. Each had independent review. Live for the
memo work: `/Users/Shared/llm-orc-runs/2026-12-02-memo-live/score.md`.

**Known in the serve as it is, recorded on #84 and #85:** the gate runs
the candidate and the round's tests in one namespace, so a test with
missing imports can pass and the verdict can depend on which file is
the solution; generated tests can write fixed paths under the machine's
temp directory and a leftover changed one recorded verdict.

**Other sessions.** A search-ensemble session works on the research
map against the remote host and its own config; it was told each time
the rig was in use. The remote host got two extra profiles from it (a
reranker and an embedding model) and one serve restart on 2026-12-02.
A candidate for the long-horizon axis, read and not tried: Pi Durable,
a checkpointing harness from the makers of the planned second client.

