# Serving Roadmap — to the North Star

Revamped 2026-07-17 for execution by non-frontier sessions (hosted-large-class lead,
hosted-mid-class implementers, hosted-small-class mechanical). The prior roadmap —
including the full trajectory table, the Arc D correction history, and the
2026-07-09 path items — is frozen verbatim in
`docs/serving-roadmap-archive-2026-07-17.md`; treat it as provenance, not
as the plan. This document is the plan. Its **State** section is rewritten
(not appended) at each update; history lives in the archive and in git.

## North star

**Full model parity through composition** (see `docs/serving.md`): llm-orc
served agentically behind OpenCode should be as functional as the frontier harness
running a frontier model, and beyond it where composition wins, all through
orchestrated small models. This is a literal engineering target. The
comparator is a frontier model PLUS its harness — behind OpenCode it reads
files, runs tests, and iterates, so "a model doesn't check its work" is not
the bar. Three levers a monolithic model does not have:

1. **Verified acceptance** — structural verification (an unverified build
   cannot ship) vs the comparator's discretionary verification (it checks
   when it or harness policy chooses).
2. **Lossless memory** — deterministic selection over the full history
   (eventually cross-session substrate) instead of attention over a
   decaying window.
3. **Zero marginal cost** — systematic coverage (more rounds, more
   verification, more retrieval) is free where every frontier token is
   billed.

Latency is the accepted trade. Two axes on top of the levers: **task
generality** (closed intent set today → catalog growth → compose-at-runtime
→ composer ensembles; the ADR-047 ladder, WS-7) and **long-horizon
operation** (the client's agentic loop is the engine; the serve is a
deterministic next-action function over a lossless record; WS-5/6).

Posture (practitioner, 2026-07-11): local-first; occasional hosted
capability in a measured seat when it is the cheapest path to the bar,
every hosted seat carried as a named buy-back target (§Seat-capability
ladder). 32GB rig is the permanent target.

**Development north star (named 2026-07-17).** The serving north star is
an *outcome* — what the endpoint does for a user. Alongside it sits a
*trajectory* target for how the codebase itself evolves: the three-layer
platform (plexus substrate · llm-orc engine · client execution surface,
see `docs/plans/2026-07-17-plexus-integration-platform-assessment.md`)
with layers coupled only through named contracts — MCP tools, the OpenAI
wire + tool_calls, the `{requirement, code, tests}` seat contract, the
client's advertised tool list — never through schemas, file layouts, or
spawn assumptions. Its steering rule: **behavior migrates downward as it
stabilizes** — from prompt rules, to bounded model judgment, to
deterministic code, to the declarative layer (YAML shapes, chain tables,
closed templates), and ultimately, for components that survive
adversarial review and stop changing across arcs, into hardened kernel
code (plausibly Rust crates on the plexus side). Every arc should leave
more behavior in a lower layer than it found it. This is the standing
answer to the rewrite question: no greenfield port; the declarative
layer is the insulation that keeps an eventual hardening cheap, and
"frozen component" status is the trigger, tracked informally the way the
buy-back ledger tracks hosted seats.

**Orientation (practitioner, 2026-12-04).** What the north star is for
and how to walk toward it, in his words.

- The product is bounded, decomposed work on local models: "a very
  specific task that's decomposed into a combination of probabilistic
  LLM calls and deterministic other calls", for example "research this
  topic and then parse the results and then find other opportunities,
  figure out ways to graph that in parsable ways for a subsequent
  task". "To me, that's very human-centered, because I'm not
  necessarily completely interested in a freewheeling, long-running
  session if it means that I can use small local models in a
  deterministic bounded way."
- Big tasks stay the aim. Setting an agentic process loose on a goal to
  "brute force toward that goal" is "certainly in the category of a
  North Star, but we cannot get there unless we're able to
  sufficiently decompose tasks in ways that can be put together by
  agents that have different kinds of expertise."
- Why local: "I'm never going to accomplish replacing" a frontier
  lab's model. "But what I can do is take the reins on my own local
  processes in ways that enable me to work in fashions that are
  adapted to local ensembles." If "the AI bubble completely implodes",
  he still wants to use language models locally, orchestrated
  "in intelligent ways, but still keep a human-centered bent".
- The crux: "an ensemble that is capable of creating other ensembles
  that can orchestrate these kinds of things in real time. To me, that
  strikes a balance."
- The lineage: "It's a bit of a classical computing, classical machine
  learning sort of task... the 90s version of AI. But if we're mixing
  in LLMs, I feel like there's a real power in that." The question he
  put: had they had such models then, "what would they have done?" A
  reading of that question (blackboards, generic tasks and task-method
  decomposition, heuristic classification, case-based reasoning,
  impasse-driven subgoaling, with a model seat where the knowledge was
  the bottleneck) is in
  `docs/plans/2026-12-04-architecture-candidates/README.md`.
- Pace: "we're nowhere near parity yet", so move coarsely. "Looking at
  the research, exploring different cognitive architectures in the
  KB-AI sense, looking at targeted models for specific tasks and
  figuring out the orchestration architecture around them in order to
  figure out a generalizable architecture" gives "more information
  than really fine-tuning one specific failure mode". "We can really
  get into the nitty-gritty when we're getting really close to
  parity." And none of the earlier work is discounted: "LLM Orchestra
  as an architecture is actually quite simple. And so if we can really
  iterate in ways that give us some experimental power, then that
  might be valuable and give us more information than we've had."
- How he works day to day, from a usage report over twelve sessions
  (2026-12-03): shell is the dominant tool (release steps, CI, deploys,
  live checks); much of the editing is markdown and documents; bulk
  changes run over many files behind a checker, piloted on one folder
  first; sessions start from a handoff and run long. A battery of
  small Python edits covers the first rung of that only.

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

### Standing directives

The target is a daily driver on existing repos, validated in real
OpenCode sessions. Free-first: local seats by default, paid runs only
in bounded slots with an estimate first. Delegate implementation and
review to cheaper subagents. The remote host runs releases, never a
checkout, and deploys on the practitioner's go. This repo names no
machine and no vendor tooling.

**Architectural principle (practitioner, 2026-11-28).** Improvements
are built into ensembles that are declarative, so that making the serve
work better is a matter of different ensemble shapes that compose model
types and cognitive architectures. Research (academic journals and
elsewhere) informs which architectures to test as shapes.

**Many shapes (practitioner, 2026-11-29).** The engine has to provide
the means for ensemble architectures that work, but one cognitive
architecture may suit one task over another, so there may not be one
optimum. Research and search tasks are multifaceted and need agentic
serving complexity just as long-running coding tasks or brute-forcing
toward a goal do. Running long toward a goal effectively could take
many shapes, and it may be possible to switch between them in a
meta-orchestration.

**Environment direction (practitioner, 2026-11-29).** The serve should
not keep its own idea of the environment: like any agent harness with a
run tool, it can create and drive the environment where the code lives
through the client. A refused candidate must not land in the working
tree, and no model-written text reaches a shell: environment setup and
runs come from a registry of closed command templates (#124).

**Coarse before fine (practitioner, 2026-12-04).** See the handoff
block above. Releases go out at milestones (2026-12-02).

### How the work is run

- **Which architecture before which fix.** While the serve is far
  behind a comparator on an instrument, an experiment varies the
  architecture and is scored coarsely on the battery: a cheap
  declarative spike, one implementer, no review rounds. The careful
  process below is for what merges after a shape wins. A defect that
  ships a wrong result silently still gets fixed, with the smallest
  change.
- **Rates before building.** Before a gate, retry or routing change is
  built, read two numbers from the round records: how often the
  situation occurs, and how often the change would flip the outcome
  when it does. Read them on the gate that is about to change
  (`rates --since`): a rate pooled over commits sent a three-hour
  experiment after a loss an earlier fix had already closed. Run
  directory names do not sort in the order the runs ran.
- **Three tiers of evidence, each filtering for the next.** Replay on
  recorded rounds (seconds, no model). Seat-level reruns on recorded
  inputs judged by an oracle (no client). The live multi-turn run
  through the real client, only for what survived. The first two can
  reject a change and never approve one.
- **Review after the first live run** for a change whose value is not
  yet shown.
- **At most two test-heavy agents at once,** and none while a timed
  run is using the rig.

### Working rules paid for (2026-11-27 to 2026-12-04)

Beyond Doctrine and the Operating notes; the stories are in the
2026-12-02 archive.

- A shape change moved the numbers; three gate-level changes were each
  stopped in review by the same fact, that a gate cannot know what an
  ask means. Ask what shape would make the failure not happen before
  adding a check.
- Do not read targets or intent out of user text with token rules. It
  was tried three times on run asks and did not converge. Either reuse
  main's reading unchanged, or use a model seat that fills a closed
  form backed by a deterministic validator.
  It was tried twice more on 2026-12-04 (an "already there" reply and a
  fix route for an ask that names a test) and both were stopped in
  review the same way. So a brief for a route or a reply that depends
  on what the ask means specifies the closed-form seat from the start,
  and its first step is a seat-level measurement on asks written to
  break it. Parity tests cover only asks someone wrote down.
- Run at most two test-heavy agents at once. Four at a time on
  2026-12-04 took reviews from ten minutes to over thirty and the three
  serving test directories from five minutes to ten.
- A free-text channel from code under test to the wire cannot be made
  safe by filtering; use a closed form (fixed kinds plus tokens from a
  strict alphabet).
- A gate or check change gets an evidence pass first (replay the
  recorded rounds; `loop_iterations` in `execution.json` makes this
  possible), then review rounds until one approves. Every first round
  found a real defect. When three rounds hit the same sub-feature,
  remove it and record the bound.
- Tell reviewers to rate plausibility: a wrong accept from text a small
  model could write blocks; forged markers and contrived reflection are
  recorded limits.
- A lenient gate change can expose a different gap: the drop rule
  passed its replay and two reviews and still shipped a red file live.
  Run the live row before deciding a neighbouring gap can wait.
- A released install is not a checkout. Check gate behavior in a clean
  install or on the remote host, not only in live rows from a checkout.
- Reviewers' probes must run inside pytest with the repository's
  isolation fixtures; a bare script that imports the caller can touch
  the real config directory.
- Live runs and test suites compete for the machine: tell agents to run
  targeted tests only while a battery is running.
- One writer per worktree: a subagent that hands back a partial report
  may still be running. Stop it before starting another there.
- Worktrees slow the suite (the doc-drift tests walk every worktree
  under `.claude/worktrees`): remove each when its branch merges or is
  parked. Branches are kept because plan notes cite commits only they
  hold.
- `serve_local_seats.sh` serves a frozen copy of the committed serving
  project, so edits in a worktree do not reach a running serve;
  uncommitted spike files are not served at all, and a child ensemble
  needs a root-level link under `.llm-orc/ensembles/`.
- The checkout's untracked `.llm-orc/profiles/*.local.yaml` re-seat the
  orchestrator on a hosted model. For a local-seats row they must be
  out of play: `seats_check.sh` fails unless every agentic seat is
  local. Record the seat table with the row.
- `opencode run` hangs when launched inside an agent's command sandbox;
  run it detached with the sandbox off. One serve per gate.
- The drivers are in `benchmarks/agentic_serving/` (`t1_battery.sh`,
  `ladder_battery.sh`, `probe_battery.sh`, `ladder_seed.sh`); commands
  in `docs/plans/2026-11-27-rebaseline/README.md`. Replay instruments
  with no model calls are in
  `/Users/Shared/llm-orc-runs/2026-11-30-replay-instruments/`; rerun
  `replay_whole_file.py` after any change to the tests-only route.
- CI runners can be several times slower than the rig: no tight timing
  bounds in tests.
- `gh release create --target` takes `main` or a full hash. The tap
  formula is bumped by a workflow on the release event, and that event
  can lag by ten minutes or more; a deploy before it lands reinstalls
  the old version, and the host's Homebrew needs a tap refresh
  (`brew update`) before the deploy script sees it.
- The command guard may refuse a push or an ssh deploy even after the
  practitioner's go; say so and hand the command over.
- The suite is about five and a half minutes in parallel, not two
  (measured 2026-12-02 with nothing else running). No one test
  dominates: about 25 serving chain tests take 8 to 18 s each, because
  every script node is a new interpreter process.
  `serving_ensemble_caller.py` sits about 200 tokens under the 35,000-token budget
  `test_real_repo_files_admit_or_refuse_at_current_size` pins (the
  budget keeps the file readable whole by the serve); move code out
  before adding to it.
- CI's macOS jobs were cancelled twice on 2026-12-02 with "not acquired
  by Runner"; a rerun of the failed job passed both times.

### Gated on the practitioner

- The paid parity runs: #167 (volume ladder) and #141 (the
  instruction-file confound), then parity table v2.
- The remote host's certificate was renewed 2026-11-25 and is valid to
  2027-02-24. Renewal already rides the homelab reconciler, whose
  doctor check renews as the normal user at 14 days left; the old root
  renewal daemon cannot work (root has neither `certbot` on its PATH
  nor the certificate directory under its home) and is the
  practitioner's to remove.
- The library submodule's invalid example ensembles
  (`neon-shadows-detective` carries a key the schema refuses).

### Known and left open

Recorded on the issues named; none is in the next tranche.

- #205: `invoke` with `input_file` reads any path the serve can read,
  and a child ensemble reference can load an ensemble-shaped file above
  the search directories. Both are documented behavior, so they wait on
  the access-level ruling. A serve already runs the scripts a client
  ships, so the containment above gives a typo'd name a refusal; it is
  not an access boundary.
- #191: profile CRUD, ensemble validate, runnable, execute and
  preflight, script get and test, and the artifact routes still answer
  a refused call with 500. `MCPServer.call_tool` has no production
  caller.
- #165: three timing tests failed once each under load on 2026-11-25
  and passed alone; the original `test_artifact_manager_integration`
  flake is still unexplained.
- A symlinked script category that points outside the scripts
  directory is refused; a symlinked script file that points outside
  still runs.
- **A second client (practitioner, 2026-11-27).** OpenCode stays the
  client for the baseline, for comparability with the 2026-09 rows.
  After it, Pi becomes the second client. The spike shows what stands
  in the way: the serve asks for `glob` and `grep`, which Pi does not
  ship (a small extension can register them); it sends OpenCode's
  argument names (`filePath` where Pi's `write` takes `path`); and it
  parses OpenCode's result text in about two dozen places. That is the
  untested half of "the serve upgrades any client".

### Owed live rows

#166 #169 #173 #171 (a constructed non-participating shape via fault
injection), #172 #176, #175, and #181 (a real build turn whose deliverable needs
an injected workspace import). #90's was the 2026-11-27 re-baseline. `update_ensemble`
has its row, on #191.

### Operating notes

Each was paid for; the stories are in the archive.

- `publish.yml` publishes the version in `pyproject.toml` on every push
  to main. Push the work at the old version, wait for CI, then push the
  release commit.
- A release is verified by a clean install from PyPI, never from the
  checkout.
- After a fix wave check the suite's wall time and `--durations`, not
  only the passed count. The suite is about five and a half
  minutes in parallel (`make test`, measured 2026-12-02).
- A suite that is green in a subagent's clean worktree is not yet green
  on main. Merge one branch at a time with `--squash`, and run
  `make test` and `make lint` on main before committing.
- Run the real thing before calling a lifecycle feature done: a serve
  on its own ports with its own config and state dirs.
- Every first review round has found something the author missed, and
  fix waves introduce defects of their own. A fix to an instrument, a
  gate or a trust boundary gets an author-independent review, and so
  does the fix to its findings.
- A lenient rule in an instrument or a gate needs a captured case
  behind it. Unknown inputs must fall to the loud side.
- A seat-level A/B (`llm-orc invoke test-writer` on a recorded input)
  is for choosing between wordings. It passed a change that then broke
  T1 live; the multi-turn run through the client is the check.
- Long runs: detached, under `caffeinate -i`, outputs under
  `/Users/Shared/llm-orc-runs/`, a done file to watch. Stop a serve
  with an interrupt to the listener on its port. Never `git stash`
  (stashes are shared by every worktree). A subagent's worktree may
  start from origin's commit; check its base and fast-forward to main.
- About thirty local branches predate two history rewrites and look
  hundreds of commits ahead of main (`agentic-serving`,
  `research/agentic-serving-corpus`, `feat/131-*`, many
  `worktree-agent-*`). Never push or merge them: a merge brings back
  removed content and old author data. Six stashes belong to no
  current session; do not apply or drop them.
- Ops: one serve per tree, restarted before every gate; the ladder is
  about 17 minutes and the probe about 10; hosted-mid implementers and
  reviewers, the lead reads every final diff.

## Timeline

Done:

- [x] v0.18.0 — agentic serving backend (declarative ensemble behind OpenCode)
- [x] v0.18.1–0.18.7 — session record #99, TDD retry #100, write-tests #98, client reads (#83), per-test gate isolation
- [x] v0.18.8–0.18.12 — run delegation (#83), fenced block grammar, gate repairs, discovery glob (#83), fix-execution (#115), #107
- [x] v0.18.13 — convergent fix (#117 rungs 1.5+2), grounded explain (#118)
- [x] v0.18.14 — chain executor (#120), deep recall (#82 core)
- [x] Meta-task slice 1 — bare-symbol glob→read grounded explain
- [x] WS-8 instrument (#131 Arcs A–D) — battery, hidden oracles, frozen rubric, hashed manifests; 5-round review gate
- [x] Arm-0 column n=3; first parity table published
- [x] #133 #134 — honesty classes closed, live-validated at 0 dishonest (run 5)
- [x] Arm-2 adapter + automatic scoring (#131); hosted-small run 2 scored (2 dishonest — frontier n=1 ceiling broken)
- [x] Battery precondition guards; CI fixes (twine metadata, pyasn1); dogfood channel (`docs/dogfood-log.md`)

Remaining, in order:

- [x] #90 — Ollama dropped; the serve owns a llama-server router (2026-09-16)
- [x] #131 — Arm-2 runs at n=3 per model, all independently J-scored (hosted-small 35/39, 4 dishonest; hosted-mid 39/39, 0)
- [x] #131 — Arm-1 GO'd + n=3 per model, independently J-scored (hosted-small 38/39, 0 dishonest; hosted-mid 39/39, 0); #147 filed
- [x] #146 — v0.18.15 RELEASED 2026-08-13 (PyPI + Homebrew green)
- [x] #148 — truncated-listing refuse merged + live-validated (3 review
  rounds; run-6 validation row); #149 filed (client-side flank)
- [x] #143 — CLOSED as an honest miss: component-subset refuted at
  class level; model gate refuted empirically (pre-registered bar,
  8b+14b, all variants); reopen rides #119 with the committed spike
- [x] #139 — context curve measured (flat through 32K recall / 24K
  synthesis; 4KB cap defensible; latency is the binding constraint)
- [x] #145 — repo-scale reads merged + live-validated (96KB cap,
  token-denominated read budget, runtime truncation backstop, #150
  fixed; five review rounds; dogfood entry 1 converted). classify.py
  refuses over-budget by design → chunked reads deferred; #151 open
- [x] #144 slice — serve-native dot-dir self-reference merged + live-
  validated (grounded self-reference for budget-fitting scripts; the
  literal classify-grounded exit stays open on the whale, riding
  #106/#151/chunked reads); #152 fixed+merged (routing fails closed)
- [x] #121 slice A — content-grep rung merged + live-validated (exit
  gate met: grep→menu→pick→AST-confirmed grounding); coverage bounds
  ride #153 (offset reads) and the truncated-listing trigger gate;
  #153 filed+fixed (client 50KB read cap refuses honestly)
- [x] #63 slice + #138 INSTRUMENT — statistics (Wilson/Fisher) and the
  volume-ladder instrument built, merged, and calibrated on arm 0
- [x] v0.19.0 released — script cache keyed on BYTES and shipped disabled
  (#160), instruments in the gate (#156), pipeline positive-completeness
  (#155 Arc A), plus #152 #154 #157 #158 #159 #164
- [ ] #167 volume paid runs (r=8 per level; awaiting practitioner go on
  cost) and #141 (awaiting go on the None condition), then parity table
  v2. #138 is CLOSED — it tracked the INSTRUMENT, which shipped; #167 is
  the spike itself.
- [ ] #126 — long-horizon 30-turn battery (#136 #137 feed the design)
- [ ] #140 memory spike (#139 closed: context curve measured); #127
  plexus substrate; #82 remainder (cross-session)
- [ ] #128 #129 #130 — task shapes toward compose-at-runtime
- [ ] #125 — Rust gate; #119 #135 — seat ladder on-signal
- [ ] #85 #84 #93 #106 #110 #114 #132 #175 #189 — platform hardening as gates demand
- [x] #166 #169 #170 merged (empty deliverable never written; empty re-fix
  candidate never accepted; `make test` independent of the working
  directory), plus loop-protocol 13-19 and the doc-drift check
- [x] #163 #168 merged after confirmation rounds (#178 taken in-arc:
  the parser is deleted); #173 merged (inert class closed 15/15); #179
  filed+fixed+merged (drift check works in worktrees)
- [x] #172 #176 merged after four rounds (runner-namespace judgment, library
  source resolution rebuilt: explicit env path trusted on existence, cwd and
  packaged candidates content-gated non-empty, `("local","")` never escapes)
- [x] #175 env-scrub slice merged (empty child env, census pinned, bounds
  named); the vocabulary half stays open on #175, riding #180/#142
- [x] #174 merged (a dead seat refuses honestly on every route; dead-seat
  refusal outranks accept/validity; stderr retained head+tail capped)
- [x] #177 merged (one resolve-and-classify observation; bare CWD refs
  anchored so PATH cannot re-resolve; identity names bytes AND location)
- [x] #171 merged (ablation control + public-binding re-fix surface; four rounds)
- [x] #182 D + B-1 merged (discovery before an unnamed build; edits keep the prior surface); #183 B measured (coder keeps thinking)
- [x] Arc 1 workspace-aware routing (#185) and arc 2 the sandbox mirrors the workspace (#184, #182 A) merged 2026-09-12
- [ ] #123 code+tests per turn (+ tests destination); #122 edit delegation; verified acceptance in the workspace; #183 A/C; #181
- [ ] #161 (holds #162) #165 — script-cache purity/imports and the -n auto flake;
  #155 Arcs B/C remainder
- [ ] North star: parity on real work, honesty column held at zero

## Doctrine (what we learned, made binding)

Rules future sessions follow without re-deriving. Each was paid for with a
measurement; provenance in the archive.

1. **Independent scoring for every judgment-bearing claim.** Author scores
   were systematically optimistic (three runs' "zero dishonest" all
   overturned). Any J-tier score, honesty verdict, or review APPROVE comes
   from a session/agent that did not author the work. Blinding is inert
   (Arm 0's prose is templated); independence plus the frozen rubric is
   the control that works.
2. **Structural lever after two prompt iterations.** Prompt rules saturate
   the 8b seat (measured twice); when a failure class survives two prompt
   changes, reach for determinism, shape change, or escalation-on-signal —
   never a third rule.
3. **Structure beats model size — but re-measure per era.** Deterministic
   gate repairs took the ladder 4/10 → 7/10 where {8b, 14b} × {think
   on/off} were identical; the 14b test-writer A/B was not a clean win.
   The doctrine goes stale as the structural breakers are removed; the
   seat ladder (#119) exists to re-test it, ≥3 runs per seat.
4. **State the invariant, not the instance.** In five review rounds,
   everything mechanically checkable held; everything patched
   instance-by-instance failed again until stated as an invariant (the
   dead-turn rule, the equality-pins-representation bug fixed in one
   oracle and left live in the next).
5. **No self-confirming metrics.** The verification-rate metric is
   WITHDRAWN, not deferred: it read a design constant on Arm 0 and a
   behavior on Arms 1/2. Crediting the serve from its own trace is
   circular. Ground truth is the WORKSPACE, never any transcript.
6. **Per-turn diagnosis is unsupported at current n.** Misses are noise
   around a rate (~5 points ride on turn 1); only aggregate rates are
   estimable. Run 2 falsified the turn-1-cascade claim. #63's statistics
   become relevant as n grows.
7. **The headline is the 2x2, never a raw count.** Raw counts have a
   degenerate optimum at refusing everything — the serve's own failure
   mode. Primary figure: `shipped_broken/shipped`, delivery beside it.
8. **Real-client validation at the earliest runnable point, never
   harness-only.** Hermetic green is necessary, not sufficient; every
   capability arc ends with a live battery row.
9. **Determinism for answers; model judgment only in bounded, low-risk,
   gate-backstopped routing; honesty-critical paths fail closed** (the #82
   two-layer split is the worked example).
10. **Free-first; estimate before paid spend; hosted seats are named IOUs
    in the buy-back ledger.**
11. **Pin the harm, not the mechanism.** Three of #177's four blockers
    were green pins measuring the code path a fix had just edited (a
    trap pin on the one shape where it held for free, an
    `assert_not_called` on the edited branch, identity pins checking
    only the digest suffix) while the defect ran a PATH impostor or
    crossed a cache. A pin must assert the OUTCOME — which program ran,
    which output crossed, what reached the wire — and go red under a
    mutant that reintroduces the defect it was written for.
12. **Which architecture before which fix, while far from parity.** At
    7 of 15 against 15 of 15 on the edit battery a day went into one
    gate fix (three review rounds), two route fixes review rejected,
    and a slice inside the current round. Far from a comparator, an
    experiment varies the architecture (a serving project of its own,
    one implementer, no review rounds, one battery run); the careful
    process is for what merges after a shape wins. A silent wrong ship
    still gets fixed, with the smallest change.
13. **Bounded structure is what the serve adds; reach is what it
    lacked; what a gate is worth is unmeasured.** The seat models bare
    in the client were right on 5 and 6 of 15 and shipped a wrong
    result on 8 and 6; the serve on the same models was right on 7 to
    8, two to four times faster, and shipped wrong on 0 to 1. Both
    ends of a hosted family cleared the battery, so the serve's misses
    were kinds of ask it had no route for. Amended 2026-12-05 (the
    entry first read "the gate is what the serve adds"): the
    files-seat candidate was right on 12 to 13 with no wrong ship, and
    a replay of one run's three refusals found each a correct edit
    refused by a wrong generated test, so its edit seats were 15 of 15
    before the gate ran. The wrong ships belong to the free loop; the
    reliability came from the files in view, a plan in a closed form
    and one whole file per call. Of that candidate's seven refusals
    over three runs, three were replayed (all correct edits), three
    name generated tests and were not replayed, and one was an edit
    that did not parse. Do not delete the gate on this: the battery
    holds no ask the edit seat gets wrong, so it cannot show a catch.
    Read a gate as the four cells of entry 7 once such asks exist.
14. **Meaning is read by a seat that fills a closed form, never by
    rules on the ask's words.** Five rule-based readings of an ask
    were built and stopped in review (three for run targets, an
    "already there" reply, a fix route for an ask that names a test):
    each misrouted ordinary asks nobody had written down. A model seat
    that fills a closed form checked by code did converge (ruff
    targets: 102 of 105 on an oracle, no wrong target). A brief for a
    route or a reply that depends on what the ask means specifies the
    seat from the start and measures it first on asks written to break
    it.
15. **Read a rate on the gate that is about to change.** A rate pooled
    over commits said a second round happened 1.6 times a ladder and
    converted nothing on tests-only asks; on the current gate it was
    0.5 a ladder, and those refusals could no longer occur. A
    three-hour experiment chased it. Run directory names do not sort
    in the order the runs ran; go by request time.
16. **An instrument's oracles are validated by someone who did not
    write them, with solutions of their own.** The edit battery's
    author validated every oracle against wrong solutions and a
    reviewer still found three wrong solutions that scored correct
    (lookup by list position, deleting while iterating, any polite
    no-change) and correct ones that scored wrong; a comparator run
    later exposed a scorer rule that misread a correct reply. A wrong
    oracle is a confident wrong number.
17. **Comparator rigor scales with closeness.** While the serve is far
    behind, a rough comparator row is enough (subagents on the hosted
    subscription, one line of caveats: no sandbox, the instruction
    files they inherit, a different harness). Tighten it when the
    serve is within a turn or two.

## Environments (tag every task)

- **RIG** — the 32GB rig (llama-server backend) with OpenCode: live batteries, Arm-0/Arm-1
  runs, seat A/Bs, latency data, plexus (local sibling repo). Ops notes:
  batteries run detached (nohup + disown, Monitor tail); `opencode run`
  wedges under the agent Bash sandbox (see memory `opencode-run-wedge`);
  cooling headroom between batteries.
- **ANY** — any session including remote containers: hermetic TDD against
  the full suite (`uv` + Python 3.11 suffice), design docs, scorer/oracle/
  adapter code, reviews, doc work. RIG-tagged validation of ANY-developed
  work is queued, not skipped: the PR says "needs rig battery" and the next
  rig session runs it.
- **REMOTE** — a remote frontier-harness session specifically: **Arm-2 battery
  runs** (subagent model overrides + continuation), GitHub issue hygiene,
  independent J-scoring and reviews (a fresh remote session is naturally
  author-independent).

## Epics

Issue lists live in GitHub: `gh issue list --label epic:<name>`. One line
per epic here; detail on the issues.

### epic:ws2-honesty — CLOSED 2026-08-12; hold the property
Zero dishonest under independent scoring, validated live. Watch: #140
(staleness cascades). Reopen only on a new independently-confirmed
dishonest outcome.

### epic:ws8-parity — the comparison IS the product claim
- [x] Instrument + Arm-0 column + parity table v1 + Arm-2 auto-scoring (#131)
- [x] #131 Arm-2 n=3; Arm-1 go/no-go + runs n=3 (all columns complete)
- [ ] #147 `_PASS_CLAIM_RE` false-positive family (three refuted captures)
- [ ] #141 instruction-file confound · #167 volume-scaling paid runs
  (successor to the closed #138, which tracked the instrument); #63
  and #131 closed 2026-11-25, their shipped scope complete
- [ ] Parity table v2 (realism rows; interval estimates)

### epic:ws3-client-surface — the serve upgrades any client
- [x] read/run/discovery delegation, fix-execution, chain executor, meta-task slice 1
- [x] #143 closed (honest miss; reopen rides #119) · #145 repo-scale reads merged+live · #148 #150 read-seam hardening
- [x] #144 slice — serve-native dot-dir self-reference merged+live (grounded exit rides #106/#151/chunked reads)
- [x] #121 slice A — content-grep rung merged+live (exit gate met; bounds ride #153)
- [x] #153 offset reads merged+live (50–96KB grounding restored; the
  #121 bound converted); remaining flanks recorded on the issue
- [ ] #149 truncation the serve cannot see (holds #151 and the #153 residuals)
- [ ] #122 edit delegation · #123 multi-file · #124 command registry · #117 fix-completion tail

### epic:ws5-long-horizon
- [ ] #126 30-turn battery + plan substrate (#136 #137 feed design)

### epic:ws6-memory
- [x] #139 context curve (flat through 32K recall / 24K synthesis; latency binds)
- [ ] #127 plexus integration · #82 remainder (cross-session record)

### epic:ws7-task-shapes
- [ ] #128 elicit-then-build · #129 refactor shape · #130 compose-at-runtime primitive

### epic:ws4-language
- [ ] #125 Rust gate (cargo runner, sandboxed executor, adequacy)

### epic:seat-ladder
- [ ] #119 escalation framework · #135 ori/eval A/B harness spike

### epic:ws9-platform
- [x] #146 v0.18.15 released
- [x] #152 fail-closed routing merged (readability-gated decisions; the misfire class refuses)
- [x] #154 interpreter PATH fragility fixed (.py runs under llm-orc's own interpreter; bare-PATH suite 50 failures -> 0)
- [x] #157 script-agent timeouts fixed (one resolver for inner and outer bounds; six nodes declare their own)
- [x] #158 script agents off the event loop (4.15s -> 1.03s; duplicate outer timeout retired)
- [x] #159 failure envelopes no longer cached (two-clause predicate; the corpus emits no boolean success)
- [x] #160 cache identity is the script's BYTES, and the cache ships DISABLED (two of six primitives are impure; a hit elided a write) — v0.19.0
- [x] #156 the 511 measurement instruments run in `make test` and CI (a regression in them used to corrupt evidence without failing a build)
- [x] #164 script-agent-architecture documents the cache that exists (the per-agent `cache:` key it showed is rejected by `extra="forbid"`)
- [x] #166 an empty build deliverable is never a client write (the fault was
  a LIVE seat with an empty artifact, not the dead seat the issue named)
- [x] #169 an empty re-fix candidate is never accepted, at source
- [x] #170 `make test` no longer depends on the ambient working directory
- [x] #155 Arc A — a node that cannot READ its input refuses (crashed shape/form_gate finished as an empty success); Arcs B/C still open
- [x] #163 an undigestable script is never cached (7 rounds + confirmation)
- [x] #168 a refusal reason names no absolute path (8 rounds + confirmation;
  #178 taken in-arc — the TestCase branch no longer parses tracebacks)
- [x] #173 an inert re-fix candidate is never accepted (closed AST whitelist)
- [x] #179 the doc-drift check knows its names inside agent worktrees
- [x] #172 #176 — an empty submodule is not a library; the gate's verdict
  comes only from tests the runner executes (four rounds)
- [ ] #155 Arcs B/C · #175 the refusal reason is a free string (holds #142 #180; env route CLOSED) · #161 script cache contract (holds #162) · #165 `-n auto` flake and test hermeticity · #85 sandbox hardening · #205 spike: access levels for a serve with clients it does not trust · #84 gate adversarial harness · #93 hot path · #106 shape home · #110 artifact quality · #114 trace cap · #132 BitNet · #189 code footprint (holds #95 #190 #195)

### epic:off-path
#80 #65 #30 #66 — closed 2026-11-25 as not planned.

## Delegation contract (updated for non-frontier sessions)

Every arc: short design doc (`docs/plans/YYYY-MM-DD-*.md`) → TDD
implementation → live real-OpenCode validation at the earliest runnable
point (RIG; queued explicitly if the implementing session lacks the rig)
→ ladder rerun + a row appended to the archive's trajectory table →
**author-independent adversarial review with an explicit wrong-accept hunt
before merge** (the review record is five-for-five on finding real
blockers the author missed).

Session roles:
- **Lead (hosted-large-class):** designs, reviews, sequencing decisions, this
  document. On entry: read §State, §Doctrine, and the card being worked —
  not the archive.
- **Implementer (hosted-mid-class):** one task card per arc, TDD, hermetic
  suite green, PR notes any queued RIG validation.
- **Mechanical (hosted-small-class):** #95-grade sweeps, doc syncs, battery
  bookkeeping, table updates from existing records.
- **Scoring/review independence (doctrine 1):** J-scores and review
  APPROVEs come from a session or agent that did not author the work; a
  fresh remote session is naturally independent. The frozen rubric
  governs; corrections are amended in the rubric, never edited away.

## Standing constraints

- 32GB rig is the permanent target; interactive latency is first-class.
- Local-first defaults; hosted seats are operator opt-in, never tracked
  (`*.local.yaml`), each carried in the buy-back ledger.
- Real-client validation at the earliest runnable point; every capability
  stage lands with its ladder rerun and a trajectory row (archive table).
- Deterministic control; model judgment only inside bounded, closed-set,
  gate-backstopped decisions; honesty-critical paths fail closed.
- Ground truth is the workspace; independent scoring for judgment claims.

## Issue index

Superseded by epic labels: `gh issue list --label epic:<name>`. Closed
2026-07-11: #31 #78 #79 #64. Closed since: #83 #98 #99 #100 #104 #105
#107–#109 #111–#113 #115 #116 #118 #120 #133 #134 #138 #139 #145 #152
#153 #154 #156 #157 #158 #159 #160 #164.

Filed 2026-08-30 from review findings, all measured, none previously
tracked: #171 #172 #173 #174 #175 #176 #177 #178, then #179 (fixed+merged)
and #180 (open) in the evening session. #172 and #176 merged after four
review rounds.

Two closed issues gate work that is tracked elsewhere: **#138**
(instrument shipped; the paid runs are #167) and **#139** (curve
measured; #140 carries the remainder).
