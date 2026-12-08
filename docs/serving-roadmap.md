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

## State (2026-12-07, clean start)

**Ranked index:** the GitHub project "llm-orc kanban"
(https://github.com/users/mrilikecoding/projects/2). THIS DOCUMENT
GOVERNS; the board is its index. Moving a card to Done closes its issue
(a board automation), so a card goes to Done when the work is pushed,
and sits at "In review" while it is merged only locally. Pushing is
gated per push.

**Archives.** Earlier State blocks are frozen verbatim in
`docs/serving-roadmap-archive-*.md`. They are provenance. Do not read
them on entry, and do not take direction from them.

### HANDOFF: read this first

**State.** Nothing is running; no serve is up. `main` is ahead of
`origin/main` (check `git status -sb`; pushing is the practitioner's
go). v0.30.0 is released and deployed; no release is cut.

**The goal (practitioner, 2026-12-05).** "I want an architecture that
composes small models in a way that can handle what a [frontier]-class
model can do. That's the crux and the north star. So without trillions
of parameters and endless compute, we are left with procedure and
memory steering targeted models of varying kinds." It is bigger than
working in a repository, and it is literal: a bad result changes the
path, never the target.

**The approach. These four are binding.**

1. **Every architecture is an ensemble.** A candidate is a serving
   project: YAML shapes and script nodes, run by the engine. Nothing
   is built beside the engine: no harness, no pipeline in scripts that
   the engine does not run. When a design needs something the engine
   cannot express, stop and name the missing primitive. That is the
   finding, and it becomes engine work.
2. **Every candidate comes from the research.** It names the idea it
   implements and what the literature says to expect from it.
3. **Every experiment runs through agentic serving with a real
   client.** Pi preferred, OpenCode otherwise. The serve is served as
   it is and the client drives it. A number that did not come through
   that path is not a result.
4. **Experiments are coarse.** One battery run per architecture, read
   by kind of request, to see which shapes are promising. One
   implementer, no review rounds, no tuning of one failure. The
   careful process is for what wins.

**Where the work happens.** Candidates, their cards and all iteration
on them live in the library repository (`llm-orchestra-library`, a
submodule here), under `serving/`: one directory per candidate, each a
serving project the serve runs through `LLM_ORC_SERVING_PROJECT_DIR`.
A working copy is checked out on branch `serving-bench`. This
repository is the engine: a bench experiment changes nothing here, and
a change here during bench work means one thing, an engine primitive.
Project tracking stays here: this roadmap, the issues and the board.

**An overlay test in the engine (2026-12-07).** A `client: write`
effect and the closed command `overlay_pytest` let an ensemble test
candidate files on a copy of the client's whole tree, on the client's
machine, with nothing landing in source (`docs/architecture.md`,
client effects). It is the primitive files-seat recorded. plan-cascade
gates on it; skeleton-narrowing and reproduction-gate still read the
whole tree and so stay on seed B.

**Ensemble cards.** Each candidate has a one-screen card at
`serving/<candidate>/CARD.md` in the library, written before anything
is built and finished after one run. The template, the rules and the
line every result is reported with are in the library's
`serving/README.md`. No card, no build. The practitioner approves
cards in batches of three or four; nothing else needs his time until
the results are in. `serving/files-seat/CARD.md` is the worked example
and names the two engine primitives the first candidate lacked: a
fan-out over a list whose length is known only at run time, and a way
for a script node to see or run the client's whole tree.

**What there is to build with.**
- The engine and the serve on main. The serve takes its serving
  project from `LLM_ORC_SERVING_PROJECT_DIR`, so an architecture is a
  directory.
- Two clients, and both drive the serve. Pi is the preferred one. The
  serve still sends OpenCode's argument names, asks for `glob` and
  `grep`, and parses OpenCode's result text; a Pi extension in the
  library (`serving/clients/pi/`) registers the five tools in that
  form, so the serve is unchanged. The battery takes any client
  through `EDIT_CLIENT_CMD`.
- Local models on the 32 GB rig: 0.6B, 1.7B, 8B, 14B, and an embedding
  model.
- Hosted seats, where a seat needs one: cheap models on the OpenCode
  Go subscription are acceptable in an ensemble seat, for example for
  planning. The practitioner's terms: minimize cost; open weights and
  zero retention; nothing that trains on requests. State the call
  count before a run. The API base is `opencode.ai/inference/go`.
- Memory: Plexus is a viable store (#127). Pi Durable, a checkpointing
  harness on the client side, is a possible strategy for long-horizon
  work (#126). Neither is wired in.
- The instrument: the edit battery
  (`benchmarks/agentic_serving/edit_battery.sh`), four seeds: A (a
  109-line package, asks a to o), B, C and D (26 to 39 files, eight
  asks each of the same eight kinds). It drives a real client against
  the serve and scores with hidden tests. A no-change reply needs a
  reader's verdict (`edit_score verdict`).

**Where the serve stands on the instrument** (through OpenCode):

| arm | seed A, of 15 | seed B, of 8 |
|---|---|---|
| the serve on main | 7 to 8 | 0 |
| one candidate ensemble (files-seat, in the library under `serving/`) | 12 to 14 | 0 |
| for scale: the smallest hosted model alone in a general harness | 15 | 8 |

Through Pi (2026-12-07, seed B, of 8):

| arm | right | shipped wrong | wall time |
|---|---|---|---|
| the serve on main | 0 | 1 | 41 min |
| skeleton-narrowing (library, `serving/`) | 2 | 4 | 7 min |
| reproduction-gate | 1 | 1 | 17 min |
| plan-cascade | 3 | 3 | 11 min |

On seeds B, C and D (of 24): plan-cascade 7 right, 9 shipped wrong,
39 minutes; agreement-gate (plan-cascade with a gate of generated
tests chosen by agreement) 4 right, 2 shipped wrong, 113 minutes. By
kind of ask and the reading: #210 and the cards. The serve on main
has no row for seeds C and D.

Read by breadth, from plan-cascade's records (#210): of 12 asks whose
correct change touches one source file, 7 right; of 6 that touch three
or more, none. On single-file asks localization is right every time
and the loss is wrong edits the gate accepts; on multi-file asks no
plan names every file.

**Candidate architectures.** The list, the classical structures behind
them and the literature read so far:
`docs/plans/2026-12-04-architecture-candidates/README.md`. Extend it
from the research before choosing; a candidate without a source does
not go on the bench.

**Where the bench stands (the entry card is #210).** Done 2026-12-07
and 2026-12-08: Pi drives the serve; six cards written, four run
(skeleton-narrowing, reproduction-gate, plan-cascade, agreement-gate),
one held (evidence-rounds), one withdrawn (split-on-failure); the
overlay test added to the engine. plan-cascade is the best shape so
far. Two check cards built on tests a small model writes both traded
wrong ships for refusals and lost right answers.

**How an experiment is scoped from here.** A card names the one term
it changes (a seat's rate, the breadth of a step, or the gate's false
accepts and refusals), predicts that term, and reads it from the
seat records; the battery confirms. Read a result on 24 asks, not 8:
a difference of one or two asks on one seed is noise. Check a run's
transcripts for compaction and its repositories for scratch files
before reading scores.

**Next steps, in order.**
1. Candidate replay, no rig time. From plan-cascade's saved records,
   apply every distinct candidate edit to its seed and score it with
   the hidden tests: on single-file asks, was a right edit among the
   candidates at all, and how many distinct candidates were there
   (one, in 11 of 24 asks)? If a right edit is usually present, the
   gate is the term to change; if not, the edit seat is, and no check
   can help.
2. A card on what step 1 names. If diversity: vary the candidates on
   purpose (an instruction per slot) and measure distinct edits and
   how often one is right. If the gate: back to the literature for a
   check that does not rest on tests a small model writes, before
   any card.
3. A breadth card for the asks no plan covers (0 of 6 where the
   correct change touches three or more files). The sourced
   candidate is J in the candidates note: the next place to edit
   comes from a dependency analysis in code. For a signature change
   that is a seat filling a closed form and a refactoring library
   applying it to every caller. Lift the three-change cap on a plan
   only inside that card.
4. Engine follow-ups from the overlay test's first live use, each
   brought to the practitioner before any change: ship the program
   once as a scratch file so a run does not carry 12,000 characters;
   let a collection error in one file not stop the run (agreement-gate
   needed 25 runs an ask to work around it).
5. Where a candidate cannot be written with the engine's primitives,
   record the primitive on the card and bring it to the practitioner
   before working around it.
6. Bring a second task class onto the bench when a shape looks
   promising: the search session's research map (#209).

**Gated or waiting on the practitioner.**
- Pushing main.
- A release and the deploy that follows.
- Paid API runs (#167, #141). Hosted subagent rows and the Go
  subscription's qualifying models are pre-authorized within reason.

**Operations.**
- Check the power source before a long run (`pmset -g batt`). A closed
  lid suspends a run.
- One model server at a time on the rig.
- Start runs detached, with the command sandbox off (the client hangs
  inside it).
- A client in front of the serve must not compact the conversation
  and should declare a very large context. A client that rewrites the
  history mid-turn makes the serve start the turn over: 148
  compactions in one ask on 2026-12-07, first misread as the read
  budget. Check a run's transcripts for compaction before reading its
  scores.
- The full suite takes 6 to 9 minutes; run it on main with a merge
  staged, before the merge commit.

**Other sessions.** A search-ensemble session works on the research
map against the remote host; tell it when the rig is in use.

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
- **A second client.** Pi drives the serve since 2026-12-07 through an
  extension in the library that gives it the five tools in the form
  the serve sends and parses. The serve itself still speaks only that
  one form: it sends OpenCode's argument names and parses OpenCode's
  result text in about two dozen places, so "the serve upgrades any
  client" holds only behind an adapter.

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
18. **The engine is the constraint, and the constraint is the
    experiment.** The question is whether llm-orc's ensembles and
    primitives can compose small models into frontier-level work. In
    December 2026 a weekend of probes was built as scripts beside the
    engine and reported as architecture progress. It showed what
    models can do in a seat and nothing about what the engine can
    express, and it hid every missing primitive. Every experiment is
    an ensemble, run by the engine, through the serve and a real
    client. If a step cannot be expressed, the missing primitive is
    the finding. Say so at the start, not after.
19. **Replay the records before fixing.** A round of fixes built on a
    reading of failure messages made things worse; a round built on
    rebuilding the failed samples from their records and classifying
    all of them fixed a different list. Keep what a run produced so a
    failure can be replayed, classify by count, then fix.
20. **A seat fails for what it is not shown; fix the evidence before
    the prompt.** A model that invents a name or a call form was
    usually never shown the real one.
21. **More model decisions compound errors; put structure in code.**
    A small model is reliable at one closed choice among concrete
    options with the evidence in view. Chains of such choices, and
    choices among abstractions, were worse than one flat choice.
22. **An empty or cut result must never read as success.** A reply
    cut by an output limit, a file reply cut at an inner code fence
    and a silently substituted model each passed as a result once.
    A missing result is a refusal.
23. **Authored seeds converge, and a development seed overstates.**
    A seed built on the pattern of another came out a clone of it,
    and a score on the seed a design was developed on fell by a third
    on an unseen one. Write the protocol before the result, and take
    held-out requests from a real repository when a shape is worth
    the rigor.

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
