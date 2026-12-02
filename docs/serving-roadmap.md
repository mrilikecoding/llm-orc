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

## State (2026-12-02 handoff)

**Ranked index:** the GitHub project "llm-orc kanban"
(https://github.com/users/mrilikecoding/projects/2). THIS DOCUMENT
GOVERNS; the board is its index. Moving a card to Done closes its issue
(a board automation), so a card goes to Done when the work is pushed,
and sits at "In review" while it is merged only locally. Pushing is
gated per push. The State section as it stood before this rewrite,
2026-09-11 through 2026-11-25, is frozen in
`docs/serving-roadmap-archive-2026-11-25.md`, including the findings
each remote-delegation arc's reviews deferred.

### Where things stand

- **Released:** v0.30.0 (2026-12-02; PyPI, GitHub release, tap formula;
  verified by a clean install: the run shape and its scripts in the
  wheel, the registry renders and refuses an option as a path, a client
  node loads). v0.28.0 and v0.29.0 went out 2026-11-30 and 2026-12-01.
  What each carries is in the handoff block below and in the changelog.
  **Deployed:** the remote host runs v0.30.0 (2026-12-02, on the
  practitioner's go; `/health` 0.30.0, the run shape and the registry in
  the installed package; no build or run turn exercised there).
- **Before them:** v0.27.0 (2026-11-30; PyPI, GitHub release, tap formula
  updated by its workflow; verified by a clean install from PyPI: the
  version, `tests_prune.py` and `whole_file_run.py` in the wheel,
  pytest importable, the gate runs a test that imports pytest, and the
  whole-file run refuses the captured red file). It carries three
  changes that go together: pytest is installed with the package
  (`14df7cad`; it was a development dependency, so an installed serve
  refused every round whose tests import pytest); a tests-only ask
  leaves out the generated tests that do not pass on the existing code
  and says which (`71cb0722`,
  `docs/plans/2026-11-29-tests-only-drop-failing/`); a generated test
  file is run once as a whole under real pytest before it ships
  (`07f203bb`, `docs/plans/2026-11-30-whole-file-pytest-run/`). Each
  had independent review rounds until one approved. **Deployed:** the
  remote host runs v0.27.0 (2026-11-30; `/health` 0.27.0, pytest
  importable there, and the released gate now runs the pytest-importing
  suite it refused on v0.26.1).
- **Before it:** v0.26.1 (2026-11-29; PyPI, GitHub release, tap formula
  updated by its workflow; verified by a clean install from PyPI). It
  adds the adequacy check fix to v0.26.0, released the same day
  (verified the same way: the version, the serving project's scripts
  with the edit control, and the loop records module are in the wheel).
  v0.26.0 carries everything
  under "Next tranche" below: the unconfirmed-write fix, the 14B
  test-writer, per-node times, the keep-alive, code and tests in one
  turn, existing tests as the spec, workspace imports, the module map,
  the re-fix evidence rule, loop records and the edit gate.
  **Deployed:** the remote host runs v0.26.1 (2026-11-29, on the
  practitioner's go; `/health` reports 0.26.1). Its first build turn
  will download the 14B model (about 8.4 GB), a seat it has not run.
- **Released and deployed before it:** v0.25.5 (2026-11-25; PyPI,
  GitHub release, tap formula; verified by a clean install). The
  remote host runs it:
  `/health` 0.25.5, embeddings 200 and 404 as expected, a traversal
  name refused on the artifact and script routes, `research-dossier`
  runnable, the homelab doctor at 12 of 12. v0.25.4 went out the same
  day with #199, #147 and #204.
- **In v0.25.5** (`f61b08d2`..`d8217cbb`, suite 6174, each fix
  independently reviewed):
  - #181: the build envelope ships the code the executor ran, and
    accepts only with that code in hand.
  - #165: every test runs from an empty directory with the router URL
    on a closed port, so the suite no longer depends on the checkout's
    untracked profiles, its library submodule, or what listens on :8080.
  - #189: the stale hand-written MCP tool list is gone; API-key
    OpenAI-compatible profiles now get `options`, `response_format` and
    the agent's `timeout_seconds` (they were dropped, so a hosted seat
    read to the 180 s default); `call_tool` dispatches every registered
    tool.
  - #191: `update_ensemble` applies `add_agents` and `remove_agents`
    (it used to write a backup and report an update it had not made),
    validates the result before an atomic write, and keeps the leading
    comment block. Every handler that turns a request-supplied name
    into a path now stays inside its directory: ensemble, profile and
    script CRUD, `get_script` and `test_script`, artifact delete,
    cleanup and reads, promote and demote, `library_copy`. Before this
    a crafted name could run a script above the scripts directory or
    remove a directory beside the artifacts base. The ensemble CRUD
    routes answer a refusal with 400 or 404, not 500.
  - #106: delete and update refuse a symlinked ensemble, so a
    project-scope delete can no longer unlink a serving shape.
- **Open issues:** 35, of which 25 are top-level. Ten are sub-issues of
  the structure they belong to: #182 (existing-repo shape) holds #122
  #123 #124; #189 (code footprint) holds #191 #192 #193; #187 holds
  #188; #126 (long horizon) holds #136 #137; #119 (seat ladder) holds
  #135. The 2026-11-25 sessions took the count from 60 by folding
  issues into the structure they were instances of, closing what had
  shipped or was not planned, and releasing #199, #147, #204, #181 and
  #106. Each closed issue says where its remainder went.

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

Where the code stands against it (2026-11-28): the seat axis composes
(the test-writer's tier is one line of YAML); the flow within a turn
does not. The module map and the re-fix evidence rule both landed as
Python in `classify.py`. Three things sit outside the shapes: a client
round trip is not an engine node, so every multi-step flow is a state
machine in `chain_plan.py` plus inference in `classify.py`; seats read
one rendered text block that each consumer parses again; the spec
source and the verifier are wired into routes. First step, after the
release: a spike that re-expresses the fix chain as a shape with a
client-effect node, to learn what the engine primitive has to be.

**The spike ran (2026-11-29)**, branch `spike/client-effect-node`, code
under `spikes/client_effect/`, note
`docs/plans/2026-11-29-client-effect-spike/README.md` on that branch;
nothing merged, no production file touched. The fix chain was written
as a 51-line shape with `client:` effect nodes, re-run from the top on
every request, each effect finding its result in the turn's history by
a deterministic tool-call id. Driven with a fake client, its tool calls
and replies match the production chain on the three recorded cases.
What it learned:
- The engine cannot say "stop here for a round trip": a node is skipped
  only when none of its dependencies succeeded, so a join after a
  pending effect runs on partial input. A transitive `suspended` status
  is needed, and child-ensemble, dispatch and loop runners turn a
  suspended child into an error today.
- Replay re-runs model nodes on every request (the build ran five times
  in one scenario), and with a sampled model an effect keyed by its
  arguments never converges; keyed by node path, the recorded call
  wins. A real build takes minutes, so replay needs a memo of model
  node outputs keyed from the history.
- Line counts came out about even on this one flow (51 YAML plus 107
  Python against about 170 lines of chain state and routing; the 224
  lines of evidence rules are reused by both). What the shape gets
  without inference: which step is next, read once, re-fix once, the
  write's path and content, confirmation by the write's own result.
  What stays inferred from text: failure shape, evidence, unseen test
  files, because the reused rules parse rendered blocks.
- Control flow that still had to be Python: a guard needing `and` (the
  predicate grammar has none), "the latest run", and rendering the
  context text for the reused rules.
Not established: routing into a shape on the first request, streaming
and cancellation under replay, effects under a loop, a client that
edits history. The next spike (agreed 2026-11-29, after ladder turn 7):
a memo for model nodes plus demand-driven skipping, measured with the
real gated build seat, and suspension carried through one child
ensemble. Its second flow should come from another task class (the
search ensemble's plan, search and expand loop is the candidate), so
the primitives are tested against more than the coding fix chain.
Nothing is planned past that.

### Next tranche: the daily driver on existing repos

Confirmed by the practitioner 2026-11-25. The last
measurements: the 7-turn existing-repo probe went 1 of 7 for the serve
against 7 of 7 for both comparators (2026-09-11, on Ollama); T1 went 0
of 10 correct on llama-server against 3 of 8 on Ollama (2026-09-27),
every miss traced to the 8B test-writer (tests with no import,
self-contradicting expectations). Neither has been run since.

0. **Done 2026-11-27, merged locally as `2db7e4f6`: the
   unconfirmed-write claim (#155).** The serve answered "Wrote
   todo.py." after the client refused the write
   (`docs/plans/2026-11-27-pi-client-spike/`). A write now counts only
   when the client's own result for that call is a recognized success
   text, in the ack, the fix chain, the history later turns read, and
   the recall ledger; anything else is answered "Write not confirmed
   for <path>". Two independent review rounds; the first found that
   OpenCode appends LSP diagnostics to its success text, which the
   exact match would have read as a failed write. Live rows and what
   was left open: `docs/plans/2026-11-27-unconfirmed-write-live/`.
1. **Done 2026-11-27: the re-baseline (RIG, free)**, on main
   `da067eb7`, local seats, records in
   `docs/plans/2026-11-27-rebaseline/`. This was also #90's owed
   regression gate.
   - **T1: 0 correct of 5**, all five refused at the build gate,
     151 to 177 s each. In four of five every test fails whatever the
     code is (`assert False, "todo.py not found or function not
     implemented"`), in both rounds; the fifth is a syntax error and
     then self-contradicting expectations.
   - **The probe: 3 of 7** (turns 2, 4, 7; it was 1 of 7). Turn 2, an
     edit of an existing file, now ships the whole post-edit file and
     is correct. Turn 4 is the seed fix. Turns 1 and 3 still route to
     the tests seat and are refused; turn 5 still runs nothing; turn 6
     now globs and reads, then hits the 780 s client timeout with
     nothing written.
2. **Diagnose T1 before touching the build round.** Every existing-repo
   slice rides on the build round, and it delivered nothing on this
   backend. Measured 2026-11-27
   (`docs/plans/2026-11-27-t1-diagnosis/`): with thinking off, the
   test-writer seat returns placeholder tests (every body an
   unconditional `assert False`) in 9 of 10 direct calls; with
   thinking on, 0 of 10, at 43 to 148 s a call against 7 s. The glob
   listing in its input raises the placeholder rate (9 of 10 against 4
   of 10 without it); recommended sampling parameters change nothing.
   T1 with only that seat's thinking on: 3 correct of 5, none shipped
   broken. With the test-writer on the 14B seat, thinking off (#119's
   named lever): the seat alone 11 real of 11 at 6 to 14 s a call, and
   **T1 10 correct of 10** over two runs at 69 to 89 s a turn. The
   probe on that variant is still 3 of 7, the same three turns: turns
   1 and 3 are the two-deliverable route (#123), and turn 6 stops
   answering after its read in both runs. The 13-turn ladder on the
   variant: 10 of 13, every miss an honest refusal (turns 6, 7, 13).
   **The seat change is on main** (one line of `test-writer.yaml`,
   practitioner's go 2026-11-27). Before it is released: an install
   without the 14B model (8.4 GB) meets the download on its first
   build turn, and the remote host has not run this seat. Why the 8B
   seat did better on Ollama is still not known.
3. **Then, in the order the baseline decides:** #182's remaining slices
   (B, the edit contract: a build whose target exists ships the whole
   post-edit file and runs the existing suite; C is #123, code and
   tests in one turn; E is #124), #122 edit delegation, and #183 A and
   C (per-node elapsed in the trace, declared context size), since a
   gated build turn takes about five minutes. Slices C and D change
   routing in `classify.py`, which is 2,820 lines with a 417-line
   `main` (measured on #130): extract the route a slice touches as a
   structural commit first, and leave the rest of the file alone.

   Where step 3 stands (2026-11-28):
   - **#183 slice A, on main (`39439f58`).** `node-times.jsonl`: the
     engine reports each node's start and end to a sink and the serve
     appends a row per event as it happens, with the loop iteration in
     the path, so a cancelled or failed turn still shows where its
     time went. Timing never rides in results.
   - **The five-minute wall, on main (`64285bb2`).** Its first live
     run showed probe turn 6 is not stuck: OpenCode 1.18.31 aborts a
     stream that is silent for 300 s and sends the request again, and
     the serve sent nothing until a turn finished, so any turn over
     five minutes was restarted until the client gave up. A streaming
     turn now sends an SSE comment every 15 s. Record and the spike
     with the real client:
     `docs/plans/2026-11-28-client-chunk-timeout/`. Live since: probe
     turn 6 runs seven to eight minutes on one request and ends with
     the serve's own answer (`docs/plans/2026-11-28-main-probe/`).
   - **#123 code and tests in one turn, on main (`5df9e455`).**
     Design, live rows and the six-round review record:
     `docs/plans/2026-11-28-code-and-tests-one-turn/`. A build ask
     that names a test file routes to the gated build; the accepted
     round's own tests ship as a second file in the same message,
     merged into the existing test file when there is one, and run on
     their own in the sandbox first. For one file the latest
     observation of its content now wins in the context.
   - **The gate provides `tmp_path`, on main (`7fdb76b1`).** A test
     needing any other fixture is not called, fails with a line that
     says so, and the retry regenerates the tests.
   - **Workspace imports, on main (`82d024a4`).** Once a turn's target
     is in view, the workspace modules it imports are read before the
     gate runs (builds, code-and-tests, fix-led and tests-only turns):
     `docs/plans/2026-11-28-workspace-imports/`.
   - **Printing code, on main (`838a0dde`).** Anything the code or a
     test printed made the gate fail as "unreadable runner output"; the
     runner's verdict now has its own channel.
   - **Existing tests as the spec, on main (`f2a30a3d`).** On a
     fix-led turn whose target's own test file has a failing test,
     that file is the spec: no tests are generated and the file runs
     exactly as written. Held only for plain test files; the sandbox
     run is a pre-check and the client's `pytest` run is the judge:
     `docs/plans/2026-11-28-existing-tests-are-the-spec/`.
   - **Rows on this tree (2026-11-28, rig idle):** T1 5 of 5 (15 of 15
     over three runs on the 14B test-writer); the probe 4 of 7 (turns
     1, 2, 4, 7), turn 1 shipping both files; the ladder 11 of 13 in
     two runs, every miss an honest refusal, turn 13 (`buggy.py`)
     converted in both.
   - **What the rows point at next:**
     1. **Ladder turn 6** (`storage.py` with json save and load): one
        pass in four runs. In the failing runs the test-writer
        imports `todo.storage`, taking the flat file for a package
        member, or writes tests judged inadequate. Turn 7 follows it.
        The module map (below) removes the import guess.
     2. **The test-writer's expectations on new behavior.** Probe turn
        3 (`main()` expected to raise `SystemExit` on success), the
        probe's control once, ladder turn 12 in two runs of four. On
        the build route round 2 holds those tests and regenerates
        only the code. No lever chosen; for tests-only asks on
        existing code, dropping generated tests that fail against it
        is the practitioner's call.
     3. **Probe turn 6:** the ask spans three files and the
        code-writer concatenates two of them into one that does not
        parse. Needs a build that can deliver several source files.
     4. **Package layouts on a fix: on main (`6de3e885`).** A fix
        reads the target's test file wherever the workspace listing
        shows it (`tests/test_storage.py` included).
     5. **The workspace root is one level too deep** when every listed
        file sits in one package directory (the root is taken from
        the listing's common directory). It has come up in three
        slices and is a candidate for its own.
     6. The code-writer's three model calls are 80 to 85 percent of a
        round (#183 slice B).
   - **Open observations:** a non-streaming run continues after its
     client has gone; the gate's verdict can be forged by the code it
     judges, and the other wrong-accept routes, are on #84; the gate's
     runner is not pytest (each test in its own process, no fixtures
     beyond `tmp_path`).

   **HANDOFF (2026-12-02, at the end of the fourth session). Read this
   block first, then the fourth session's update below it for the
   evidence. The older "Start here" list further down is superseded.**

   **State.** Nothing is running, nothing is uncommitted, `main` equals
   `origin/main` at the commit that adds this block. No worktrees exist;
   every branch is kept. v0.30.0 is released and deployed. One fix is on
   main after it (`85b3dde0`: the ensemble file search survives a
   directory that vanishes under it; a CLI test searched the shared
   temp directory and failed once in CI).

   **Start here: the memo for model nodes** (practitioner agreed
   2026-12-02; the main line is the client-effect primitive).
   - Why first: under replay a model node re-runs on every request of a
     turn, and a sampled model does not repeat itself, so nothing with a
     model call upstream of a client effect can be built yet. It also
     unlocks a model seat for command selection, the proper fix for
     "no ruff target is honored".
   - Evidence in hand: `spike/engine-2` (note
     `docs/plans/2026-11-30-engine-spike-2/README.md` on that branch):
     a memo keyed (turn, node path, input) took model-node runs from 5
     and 3 to 1 each; a lost memo costs one re-run and nothing else ONLY
     when the effect the model feeds is keyed by path, not by its
     arguments; the key needs a digest of the node's own config.
   - The design choice it forces: what scopes the key (turn-scoped
     misses when a client rewrites earlier history; input-only replays
     an old sample when the user asks again). Bring that to the
     practitioner with a recommendation.
   - Then, in order: the fix chain as a shape (write effects,
     `key: path`); effects in loops; the edit verified in a client-side
     scratch copy; a model seat for command selection; a second
     client's tool and argument names.
   - Checklist: a short design note first; engine half then serving
     half; independent review of each (every round this session found
     real defects); the real client at the earliest runnable point
     (probe asks 4 and 5 and a ladder are the regression check, about
     35 minutes: copy `2026-12-02-client-effect-final/run.sh`).

   **Parked, each on its branch with a plan note, none merged:**
   `feat/build-drop-step` (review: when the ask names a new function
   nothing anchors which tests may be dropped), `feat/retry-regenerates-tests`
   (fired twice live, converted 0 of 2), `feat/exit-stderr-in-report`
   (the argparse reason; no live opportunity in three probe runs),
   `spike/engine-2`, `spike/outcomes-graph` (table in
   `2026-12-01-outcomes-spike/`), `spike/edit-shapes` (the oracles the
   scoring uses: `git show spike/edit-shapes:spikes/edit_shapes/oracles.py`).

   **Open on the daily-driver side:** probe ask 6 needs a round that
   delivers several files; probe ask 2 should say "already there";
   the two wrong ladder turn-2 accepts are #128's shape (an ask that
   leaves the representation open); a second round rarely converts (9
   of 85), so a retry needs a different shape or seat, not a note.

   **Working rules paid for in this session** (beyond Doctrine and the
   notes below):
   - A shape change moved the numbers; three gate-level changes were
     each stopped in review by the same fact, that a gate cannot know
     what an ask means. Ask what shape would make the failure not
     happen before adding a check.
   - Do not read targets or intent out of user text with token rules.
     It was tried three times on run asks and did not converge. Either
     reuse main's reading unchanged, or use a model seat that fills a
     closed form backed by a deterministic validator.
   - A free-text channel from code under test to the wire cannot be
     made safe by filtering; use a closed form (fixed kinds plus tokens
     from a strict alphabet).
   - Build then measure before merging: three mechanically correct
     changes converted nothing live and stayed unmerged.
   - Reviewers' probes must run inside pytest with the repository's
     isolation fixtures; a bare script that imports the caller can
     touch the real config directory.
   - Live runs and test suites compete for the machine: tell agents to
     run targeted tests only while a battery is running.
   - Worktrees slow the suite (the doc-drift tests walk them): remove
     each when its branch merges or is parked.

   **HANDOFF (2026-11-30, at the end of the third session). Read this
   block first; what it replaces is in git history and in the plan
   directories it names.**

   **Update (2026-11-30, fourth session). Read before "Start here";
   it changes items 1 and 2.**
   - **Released: v0.28.0** (2026-11-30; PyPI, GitHub release, tap
     formula updated by its workflow; verified by a clean install from
     PyPI: the version, the code-first round, its seat and scripts in
     the wheel, pytest importable, and the installed router picks the
     same round as the checkout on the recorded round inputs). It
     carries the two changes below. **Not deployed:** the remote host
     still runs v0.27.0; the deploy needs the practitioner's go.
   - **Decided by the practitioner:** edit turns go to a code-first
     round (item 2, option B). And: when a build only adds names the ask
     did not mention, the serve ships it and says so; it does not refuse.
   - **In v0.28.0 (`208dda5d`):** on an edit
     the executor runs the tests once more on the file as it was plus
     the candidate's unrequested additions; when they all pass there
     the write is preceded by one sentence ("Note: this adds load_todos,
     save_todos to todo.py. Its tests pass with only those added, so
     they show no other change to todo.py."). Verdicts are identical to
     before on 223 recorded build rounds; the sentence fires on three,
     the three recorded wrappers-only turn-7 accepts.
     `docs/plans/2026-11-30-edit-gate-new-names/`. Two refusing versions
     were built and dropped first: one read the test text and refused
     correct persistence edits; one refused on the extra run and was
     blocked in review because it refuses every correct "add a way to X"
     edit whose function the ask does not name. No deterministic check
     separates that from the wrappers-only shape.
   - **Item 1's evidence pass is done and changes its scope.** The drop
     step replayed on recorded live build rounds
     (`2026-11-30-replay-instruments/replay_gate.py`, outputs beside it)
     converts 31 refused rounds. On edits of an existing file every
     conversion is correct by the edit-shapes oracle except one: a
     turn-7 round whose dropped test was the only one that checked
     persistence. On NEW files four of ten conversions are not clean
     (a `complete_todo` with no `add_todo`, a `storage.py` that fails on
     a bare filename). So the drop step is for edits only, and never
     when the survivors pass with only the additions (the signal above).
     Ladder turn 2 would convert in 3 of 3 ladders on v0.27.0.
   - **Edit-shapes records under the drop step** (30 rounds a shape,
     accepted and correct / accepted and wrong): released 5 / 0, code
     first 15 / 3, contract first 12 / 2. Code first's three wrong
     accepts are all the "complete_todo" input.
   - **In v0.28.0 (`e9070ee3`): the code-first round.** A
     fresh round on an edit of a file the gate knows whole (gather's
     `prior_status` known, decided by gather's own code) dispatches to
     `build-code-first-round`; everything else routes as before.
     `docs/plans/2026-11-30-code-first-edit-round/`.
   - **Live row on `e9070ee3`** (real client, local seats,
     independently scored with files exercised, turn 2 and turn 7 by
     the edit-shapes oracles; `2026-11-30-code-first-live/score.md`):
     T1 4 of 5 (one refusal on the unchanged tests-first round);
     ladders 12, 10, 13 of 13 counting turn 9's expected refusal as a
     pass, against 11, 11, 11 for v0.27.0 on the same instruments; probe
     3 of 7 (asks 1, 4, 7), unchanged. No reply contradicts the
     workspace. Shipped wrong 3 of 29.
     - Turn 7 ("persist todos") persists in 2 of 3 ladders (it was 0 of
       3); the third is refused after turn 6 shipped a `storage.py` that
       fails on a bare filename (tests-first round, new file).
     - Turn 2 ("add complete_todo") ships in 3 of 3 (it was 0 of 3):
       one correct, two wrong by the oracle (one removes the item, one
       moves the list to dicts and changes `add_todo` with it). This is
       the ask that leaves its meaning open, at about the rate the
       measurement gave for it.
     - The additions sentence did not fire (no wrappers-only file was
       produced). Probe asks 2, 3 and 6 now run code-first and are
       still refused.
   - **The drop step is built and parked** (`feat/build-drop-step`, not
     merged; its replay instrument is on that branch). Review found the
     structural gap: when the ask names a new function, every test
     fails on the old file because the function is missing, so nothing
     anchors which tests may be dropped (an off-by-one candidate whose
     value tests are dropped is accepted on its error-path tests).
     Decide it on live code-first rounds, where tests are written from
     the candidate.
   - **Second engine spike ran** (`spike/engine-2`, not merged,
     `docs/plans/2026-11-30-engine-spike-2/README.md` there; stubs and a
     fake client only). A memo keyed (turn, node path, input) takes
     model-node runs from 5 and 3 to 1 each under replay; suspension
     carries through a child ensemble and a loop body in about 20 runner
     lines; one edit turn verified in a client-side scratch copy runs as
     a loop shape at two client round trips a retry round. A pending
     child reads as success today, it does not raise. Two engine
     defects found on main: `and` in a `when:` or `until:` is silently
     true, and `when:` on an input field silently never runs. Owed: the
     memo with the real build seat; the search loop itself.
   - **Released: v0.29.0** (2026-12-01; PyPI, GitHub release, tap
     formula; verified by a clean install: the version, `round_anchor.py`
     in the wheel, `and` evaluates, a malformed predicate is refused at
     load). **Deployed:** the remote host runs v0.29.0 (2026-12-01, on the
     practitioner's go; `/health` 0.29.0, the code-first round and the
     anchor script in the installed package; no build turn run there).
   - **In v0.29.0:**
     - `9773ef77`: a failed model seat still ends a build round in a
       refusal and a retry. Each round shape has an `anchor` node that
       `gather` depends on. Recorded bound: the engine does not count a
       node that ran under `on_dependency_failure: run` as succeeded,
       which is why an anchor is needed.
       `docs/plans/2026-11-30-failed-seat-envelope/`. No live row (it
       needs a seat to fail).
     - `c46f0cf8`: `when:` and `until:` predicates support `and` and
       refuse what they cannot read at load and at evaluation (`and`
       used to be always true; `${gate}` and `${c.}` too); a `when:`
       may read a node of an earlier phase or `${input.field}`;
       `create_ensemble` validates before writing; a by-name lookup of
       an ensemble that does not load says why. Three review rounds.
       The grammar is in `docs/architecture.md`, "Predicates".
   - **Why the probe's build asks are still refused** (round records of
     `2026-11-30-code-first-live`): ask 2, the method is already there
     and the reply declines instead of saying so; ask 3, the generated
     tests call the existing CLI wrongly (argparse exits 2), the call
     fails the same way on the file as it was, and the retry held the
     tests and regenerated the code; ask 6, three files in one
     deliverable that does not parse. On the records, 16 of 45 refused
     edit rounds have failing tests that fail the same way on the old
     file (`2026-11-30-replay-instruments/same_on_prior.py`): the
     candidate made no difference to them, so holding the tests is the
     wrong retry. Asks 3 and 6 are shape work (which side moves on a
     retry; a round that delivers several files); ask 5 (run a
     command) is the one that needs client effects.
   - **The retry rule for probe ask 3 was built and is NOT merged**
     (`feat/retry-regenerates-tests`, `b90575ca`; plan note and a replay
     script on the branch). On a refused edit the executor names the
     failing tests whose report is identical on the file as it was and
     is not a failed assertion; when all are, round 2 is a fresh round
     with a note quoting the failures instead of a held round. Verdicts
     are unchanged. Three probe runs on that branch
     (`2026-12-01-retry-side-probe`, local seats, read from the serve's
     records, not independently scored): the rule fired on ask 3 in two
     runs and round 2 was refused both times (once with the same
     wrong CLI call again, once with a different failure); in the third
     run ask 3 was accepted in round 1 with no retry. So the mechanics
     work and it converted 0 of 2. Left unmerged.
   - **The reason for an argparse exit, built and NOT merged**
     (`feat/exit-stderr-in-report`, `8396b7dd`, reviewed twice). A first
     version quoted the failing test's stderr and was dropped in
     review: free text from the code under test is a leak channel no
     separator check closes, and replacing `sys.stderr` changed
     verdicts. The second records the message argparse passes to its
     own `error` method and reports a closed form, `SystemExit: 2
     (argparse: unrecognized arguments: --store, x)`: a kind from a
     fixed list plus tokens from a strict alphabet. Three probe runs on
     it (`2026-12-01-argparse-form-probe`): ask 3 never produced an
     argparse exit (accepted once in round 1, refused twice on other
     failures), so there was nothing for it to convert. Over the day's
     six probe runs ask 3 was accepted in round 1 twice and hit the
     wrong-CLI-call failure in two. Left unmerged until a run shows it
     converting.
   - **On main (`68c6d92b`, pushed, not released): client effects as
     engine nodes, first slice.** Practitioner's direction 2026-12-01:
     this is the main line. Design and as-built notes:
     `docs/plans/2026-12-01-client-effect-slice/`; node kind and
     registry in `docs/architecture.md`.
     - A node `client: run` asks the client to run a command from a
       closed registry (`pytest`, `ruff check`; engine code,
       `core/execution/effect_commands.py`), finds its answer in the
       turn's history by a deterministic id (`call_fx` + a hash of a
       per-turn salt, the node path and the command), and suspends the
       nodes after it. A run with a suspended node has status
       `suspended`, no deliverable, its pending calls on the result
       (test `suspended` before `has_errors`: a run can be both).
       Suspension crosses `dispatch:`, child ensembles and fan-out; a
       loop body with a client node is refused.
     - The serve side is `web/serving/client_effects.py`: the ledger and
       salt from the conversation, pending calls sent as tool calls, and
       an honest end of turn when a tool result does not match the call
       issued (edited echo, renamed ids, an orphan result).
     - First flow: `run-command` (select, client run, verdict). "Run the
       tests" keeps main's command and reply (parity test over 190 asks
       against main's script); "run ruff check" runs `ruff check .` and
       the reply says "(the whole project)". The fix chain keeps its own
       run path.
     - Live, real client, local seats (`2026-12-02-client-effect-final`,
       read from transcripts, not independently scored): the client
       keeps the ids verbatim; probe asks 4 and 5 answer in seconds with
       no model call (ask 5 had never converted); ladder 13 turns as
       before; probe 5 of 7 in that run (asks 1, 3, 4, 5, 7; ask 3 by
       sampling).
     - Review record: five review rounds across the engine and serving
       halves; no command-injection or ledger-forgery break found.
       Reading TARGETS out of the ask with token rules was tried three
       times and cut: it did not converge (false refusals and silent
       narrowing on ordinary asks). Selection now reads no targets. A
       model seat filling the closed form is the planned replacement
       and needs the memo.
     - Known limits: no ruff target is honored; pytest directories,
       options and node ids behave as on main; "run the tests and ruff"
       runs ruff only; the pytest verdict reader (shared with the fix
       chain, unchanged) reads the last three lines and can report a
       pass after an earlier failing summary; a turn with two pending
       calls where the client answers one ends with the unmatched text.
     - Next on this primitive, in order: the memo for model nodes; the
       fix chain as a shape (write effects, `key: path`); effects in
       loops; the edit verified in a client-side scratch copy; a model
       seat for command selection; a second client's tool and argument
       names.
   - **What the records say about the retry in general**
     (`spike/outcomes-graph`, table in `2026-12-01-outcomes-spike/`):
     of 85 two-round turns 9 converted; on an edit a held round 2
     converted 1 of 26 and a fresh one 4 of 28; a tests-only retry 0 of
     10. A second round with the same seats and a note mostly costs
     time. Two things a retry does not have today: the failing test's
     own stderr (for the CLI ask the sandbox report says "SystemExit:
     2" and drops argparse's usage line, which names the mistake), and
     a different shape or seat for the second attempt. The table has
     only 14 distinct asks, so a shape router needs a wider battery
     before it needs a memory. The same spike put the table in a graph
     store: harder than the table for counts and rates, useful for
     finding past asks that resemble a new one; a memory read or write
     node needs a sanctioned way for a script node to call a service,
     which the engine lacks (the search loop's embeddings need is the
     same gap).
   - **Probe ask 5** ("run ruff check and report") routes to a gated
     build whose tests shell out to `ruff`; it needs the command
     registry (#124) and a client run, not a build.
   - **Worktrees:** all were removed 2026-12-02 on the practitioner's
     word; every branch is kept and holds its work (the lists of kept
     worktrees further down are history). The doc-drift tests walk every
     worktree under `.claude/worktrees`, so a pile of them slows the
     suite.
   - **Open, in order:** a retry that regenerates the tests when the
     failing tests fail the same way on the old file (probe ask 3); the
     two wrong turn-2 accepts, #128's shape (an ask that leaves the
     representation open); a multi-file round (probe ask 6); the engine
     primitive for client effects with the memo and suspension, one
     real flow with the real client (probe ask 5, client-side
     verification); the drop step decision; the outcomes-graph spike
     (round records as a queryable graph of task class, shape, seat and
     outcome, the signal a shape router would use).

   **Start here.** Nothing is running and nothing is uncommitted.
   `main` is at the commit that adds this paragraph; check
   `git status -sb` against `origin/main` (the handoff commit may be
   one ahead, pushing is the practitioner's go). v0.27.0 is released
   and deployed. The next task is the practitioner's choice among the
   three below; ask before starting, then follow the checklist.

   1. **A drop step on BUILD rounds** (the session's recommendation,
      about half a day). Target: edits whose effect the ask leaves
      open. Ladder turn 2 ("add a complete_todo function") shipped in 0
      of 3 ladders on v0.27.0 and turn 7 in 1 of 3; on the edit-shapes
      records the released round wrote a correct `complete_todo` 5 of 5
      times and accepted 1, and with the drop step replayed it accepts
      all 5 with no wrong accept (30 rounds: accepted and correct 2 to
      7, accepted and wrong 0 to 0). Checklist:
      - Evidence first: `spikes/edit_shapes/replay_prune.py` on the
        edit-shapes records (done, numbers above), then the same replay
        on the BUILD rounds of the recorded live runs (not done: read
        `loop_iterations` under the build's dispatch in
        `/Users/Shared/llm-orc-runs/2026-11-30-whole-file-live/` and
        `-drop-failing-live/`, ladder turns 2, 6, 7 and probe turns 3
        and 6). Count per turn what is dropped, whether the survivors
        still fail on the file as it was (the edit gate) and stay
        adequate, and hand-read every newly accepted candidate: a drop
        on a build round lets the candidate outvote its tests, so a
        wrong candidate that some tests rightly fail must not convert.
      - Shape: `probe` and `prune` nodes in `build-gated-round` (and
        decide for `build-code-round`, the held round, where round 1's
        tests are the spec); reuse `tests_prune.py`; the write message
        names what was left out (the `preamble` path exists).
      - A deterministic check for a usage example left in the file
        (module-level calls after a self-import), the one wrong accept
        of the code-first arm that needs no judgment.
      - Review rounds until one approves (every first round found a
        real defect in this session), then T1 x5, three ladders and the
        probe, independently scored.
   2. **The edit-turn shape** (waits on the practitioner): keep the
      released test-first round (plus item 1) at zero wrong accepts, or
      route edit turns to a code-first round, which delivers about half
      of such edits with a wrong accept about one time in six on the
      recordings. Needs routing that picks a round shape by kind of
      turn. Numbers under "The edit-shapes measurement" below.
   3. **The second engine spike** (agreed to follow turn 7): model-node
      memo, suspension through a child ensemble; flows: one edit turn
      verified on the client side (the environment direction below)
      and the search ensemble's loop.

   **Working notes from this session** (beyond those further down):
   - A released install is not a checkout: pytest was missing from
     releases for as long as the gate has injected it. Check gate
     behavior in a clean install or on the remote host, not only in
     live rows from a checkout.
   - A lenient gate change can expose a different gap. The drop rule
     passed its replay and two reviews and still shipped a red file
     live, because the failing test it removed had been what refused a
     file with a second defect. Run the live row before deciding a
     neighbouring gap can wait.
   - Replay instruments for the tests-only route (no model calls) are
     in `/Users/Shared/llm-orc-runs/2026-11-30-replay-instruments/`;
     rerun `replay_whole_file.py` after any change to that route.
   - One writer per worktree: a subagent that hands back a partial
     report may still be running. Stop it before starting another in
     the same worktree.
   - The async handling of the whole-file run was hit by three review
     rounds and removed (recorded bound in its plan note).
   - Worktrees kept: `spike-edit-shapes` (the measurement's code and
     results, not merged), `gate-pytest-runtime`,
     `tests-only-drop-failing`, `whole-file-pytest-run` (merged; their
     branches hold the per-commit history the squashes dropped).

   **The remote host** runs v0.27.0. Its first build turn downloads
   the 14B model (about 8.4 GB) if it has not run one since v0.26.

   **The edit-shapes measurement (finished 2026-11-30).** Branch
   `spike/edit-shapes` (`94979c09`, not merged), note and results table
   in `docs/plans/2026-11-29-edit-shapes-spike/README.md` there, records
   in `/Users/Shared/llm-orc-runs/2026-11-29-edit-shapes-2/` and `-3/`.
   Question: ladder turn 7 ("update todo.py to persist todos using
   storage.py") never shipped a file that persists, because the ask
   fixes no observable interface and a test-first round leaves the
   test-writer to invent it. Four round shapes on six recorded edit
   inputs, 30 calls each, round 1 only, candidate judged by an oracle:

   | shape | candidate correct | accepted and correct | accepted and wrong | refused, candidate correct |
   |---|---|---|---|---|
   | released (tests first) | 17 | 2 | 0 | 15 |
   | contract first | 17 | 9 | 2 | 8 |
   | code first | 26 | 10 | 3 | 16 |
   | code first, tests from names only | 22 | 0 | 1 | 22 |

   - The same code-writer is right far more often when it writes
     first. The last two rows share an identical code-writer step and
     differ by 4, so about 4 in 30 is sampling variation.
   - Every wrong accept of the contract and code-first shapes is on one
     input, "add a complete_todo function that marks a todo done", which
     leaves the representation open: a candidate that removes the item,
     with tests that assert the removal; a usage example left in the
     file that runs on import (closable by a deterministic check); a
     function that needs a dict while `add_todo` stores strings.
   - Tests written without seeing what the change does (names and
     parameters only) do not pass: that arm is closed.
   - A drop step on build rounds, replayed on the 120 records with no
     model calls (`spikes/edit_shapes/replay_prune.py`): accepted and
     correct rises by 5 in every shape (2 to 7, 9 to 14, 10 to 15, 0 to
     5) and accepted and wrong does not change.
   - The first scoring called the complete-todo candidates wrong
     because the oracle seeded strings into the list; fixed on the
     branch and checked against a hand-read of all 15.
   **Not decided (the practitioner's call):** whether edit turns get a
   shape that delivers about half of such edits with a wrong accept
   about one time in six (code first plus the drop step is the
   session's pick), or stay at zero wrong accepts and about 7 in 30
   (the released round plus the drop step). If a shape is chosen: a
   design note, routing that picks a round shape by kind of turn, and a
   live ladder check for edit turns only.

   **Live rows (2026-11-30, real client, local seats, independently
   scored, shipped files exercised).**

   | tree | T1 | ladder | probe | files shipped red |
   |---|---|---|---|---|
   | v0.26.1 | | 11, 11, 12 | 3 (1, 4, 7) | 0 |
   | `71cb0722` (drop rule) | | 11, 11, 7 | 3 (1, 4, 7) | 1 |
   | `07f203bb` (plus whole-file run) | 5 of 5 | 11, 12, 11 | 3 (1, 4, 7) | 0 |

   Records: `/Users/Shared/llm-orc-runs/2026-11-30-drop-failing-live/`
   and `2026-11-30-whole-file-live/`. No reply contradicts the
   workspace in either.
   - On `71cb0722`, ladder 1 turn 4 shipped a red file: the drop rule
     left out one test and the three survivors pass one at a time and
     fail as a file (they share the module's `todos` list). Before the
     drop rule that round was refused for its failing test. Second
     capture of the gate's runner not being pytest (#84); on the
     recordings 2 of 61 accepted tests-only files fail as a whole file,
     these two, and the whole-file run refuses both and none of the
     other 59. Ladder 3's 7 was turn 1 refused for invented test
     expectations on the build route, with four turns cascading; T1
     then went 5 of 5, so it reads as noise.
   - On `07f203bb`, all nine tests-only turns went through the
     whole-file run and passed it; the drop rule fired once (ladder 3
     turn 12, two float-equality tests left out, the file passes
     whole). **Owed:** the whole-file REFUSAL has not been seen live
     (it is pinned through the real scripts on the two captured files),
     and no build's companion file was refused live either. Turn 7
     was ACCEPTED in one ladder of three (ladder 2, counted in its 12),
     but the file is wrappers-only: it adds `save_todos` and
     `load_todos` that call storage and leaves `add_todo` unchanged, so
     nothing persists (the edit-shapes persist oracle says
     `unchanged`). The ladder's own turn-7 oracle passes that shape, so
     by the stricter reading the row is 11, 11, 11 and this is an
     accepted-and-wrong build, on a route this release did not change.
     Earlier rows that count a turn-7 pass were scored by the same
     lenient oracle. turn 2
     ("add complete_todo") shipped in none of three and takes 150 to
     470 s to refuse.
   - Refusal texts a user cannot act on, seen in these runs: "Another
     round needed: tests did not pass", "the deliverable for todo.py no
     longer defines add_todo; an edit must ship the whole updated
     file", "Seat contract not met: Assertion ..." (#175).

   **Environment direction (practitioner, 2026-11-29).** The serve
   should not keep its own idea of the environment: like any agent
   harness with a run tool, it can create and drive the environment
   where the code lives (make a virtual environment, install the test
   runner, run the suite) through the client. Two things differ from a
   frontier harness and are the design work: a refused candidate must
   not land in the working tree, so candidates are tested in a scratch
   copy on the client side before the write; and no model-written text
   reaches a shell, so environment setup and runs come from a registry
   of closed command templates (#124). The serve-side sandbox stays as
   a fast first check. Cost is not measured: it puts client round trips
   inside the retry loop, which the engine cannot suspend for yet. This
   is the subject of the second engine spike, with one edit turn
   verified on the client side as its coding flow.

   **What the two sessions did, in order** (the first session's work is
   steps 0 to 3 above; the second took over at the module map):
   1. Module map (`35d58d21`): the seats are told how each workspace
      file is imported. `docs/plans/2026-11-28-module-map/`.
   2. Re-fix evidence rule (`af23b5c7`): after a fix-led write and a
      red run, the target is rewritten again only when a failing test
      exercises it. `docs/plans/2026-11-28-refix-needs-evidence/`.
   3. Loop records (`c8506268`): every loop iteration's node results
      are in `execution.json` as `loop_iterations` (each build round's
      tests, candidate, report, verdicts).
      `docs/plans/2026-11-28-round-records/`.
   4. Edit gate (`7c28de4c`): on an edit the round's tests must fail
      against the file as it was. Five review rounds. Recorded bound: a
      test that only refers to something new (an import, `callable`,
      `hasattr`) counts. `docs/plans/2026-11-28-edit-tests-must-fail-without-it/`.
   5. v0.26.0.
   6. Adequacy check (`37c8f947`): a value a call produced counts
      through a name. Three review rounds.
      `docs/plans/2026-11-29-adequacy-derived-values/`. v0.26.1.
   7. Client-effect spike (branch `spike/client-effect-node`, not
      merged): see "The spike ran" under the architectural principle.
   8. Turn-7 diagnosis and the edit-shapes spike (above).
   9. A third session (2026-11-29 to 30): the deploy, the pytest
      dependency, the drop rule, the edit-shapes read, the live row.

   **Scores on v0.26.1's code** (real client, local seats,
   independently scored, shipped files exercised): ladder 11, 11, 12
   of 13; probe 3 of 7 (turns 1, 4, 7; turn 2 is refused by design
   with the method on disk; turns 3, 5, 6 miss). Turn 6 passes 3 of 3.
   No reply contradicts the workspace.

   **Open, ranked.**
   1. Edits whose effect the ask does not specify (ladder turns 2
      and 7): items 1 and 2 of "Start here".
   2. The second engine spike: a memo of model-node outputs plus
      demand-driven skipping, and suspension carried through a child
      ensemble; flows: one edit turn verified on the client side (the
      environment direction above) and the search ensemble's plan,
      search and expand loop. The search session listed what that loop
      needs from the engine: `and` in loop and `when:` predicates over
      a script's JSON, `when:` on a field of the ensemble input,
      fan-out capped per backend with the timeout starting at dispatch,
      a portable way for a script to reach the serve's embeddings, and
      a sanctioned per-ensemble cache.
   3. Invented expectations on the BUILD route (ladder 3 turn 1 on
      2026-11-30, probe turn 3): a drop step is measured for build
      rounds on recordings only (edit-shapes, above).
   4. The refusal text when a code-writer call fails is internal
      ("Seat contract not met: Assertion 'envelope-carries-artifact'
      ...", ladder 2 turn 2 on 2026-11-30): #175.
   5. Multi-file builds (probe turn 6), the command registry #124
      (probe turn 5), the workspace root one level too deep, #183
      slice B, the hosted-orchestrator baseline row, Pi as second
      client. The code-writer receives the test-writer's output as a
      whole JSON run record that repeats the round input (seen in the
      edit-shapes spike): worth measuring.

   **Working rules that were paid for in these two days** (beyond
   Doctrine and the Operating notes):
   - A gate or check change gets an evidence pass first (replay the
     recorded rounds; `loop_iterations` makes this possible), then
     review rounds until one approves. Every first round found a real
     defect. When three rounds hit the same sub-feature, remove it and
     record the bound (the edit gate's stubs).
   - Tell reviewers to rate plausibility: a wrong accept from text a
     small model could write blocks; forged markers and contrived
     reflection are recorded limits.
   - Live runs: `serve_local_seats.sh` serves a frozen copy of the
     committed serving project, so edits in the worktree do not reach
     a running serve; uncommitted spike files are not served at all,
     and a child ensemble needs a root-level link under
     `.llm-orc/ensembles/`. Keep the rig free of test loops during a
     scored run.
   - CI runners can be several times slower than the rig: no tight
     timing bounds in tests (one 0.5 s bound failed the first release
     push).
   - `gh release create --target` takes `main` or a full hash.
   - The tap formula is bumped by a workflow on the release event, and
     that event can lag by ten minutes or more. A deploy before it
     lands reinstalls the old version; the host's Homebrew also needs a
     tap refresh (`brew update`) before the deploy script sees it.
   - The command guard may refuse a push or an ssh deploy even after
     the practitioner's go; say so and hand the command over.
   - Branches from this work are kept because the plan notes cite
     commits only they hold; their worktrees were removed. Remaining
     worktrees: `spike-edit-shapes`, `gate-pytest-runtime`,
     `tests-only-drop-failing`, `whole-file-pytest-run` and the earlier ones the
     first session listed, including the dirty `agent-a6169a7f33723bcbb`,
     which is the practitioner's to decide.

   **Answered by the practitioner (2026-11-29):** the deploy (done);
   a tests-only ask drops generated tests that fail against existing
   code and says how many (built); the dirty worktree is left alone.
   The whole-file pytest run was first set aside in favor of client-side
   verification, then built when the live run shipped a red file.
   **Waiting on the practitioner:** which of the three tasks under
   "Start here" comes next, and the edit-turn shape.


Before step 1, checked 2026-11-25:

- **Seats (decided by the practitioner, 2026-11-25).** The baseline is
  taken on local seats only, which matches the earlier rows and costs
  nothing. The checkout's untracked `.llm-orc/profiles/*.local.yaml`
  re-seat the orchestrator on a hosted OpenAI-compatible model, so they
  must be out of play for that row: confirm the seat table from the
  running serve and record it with the row. A second row with the
  hosted orchestrator override then shows what that seat buys. It is
  not comparable with any hosted-seat result from before v0.25.5, when
  a keyed seat ignored its `timeout_seconds` and `options`.
- **The drivers exist and were run once each (2026-11-27).**
  `docs/plans/2026-11-27-rebaseline/README.md` has the commands. In
  `benchmarks/agentic_serving/`: `serve_local_seats.sh` starts a serve
  on the committed serving project with an empty global config;
  `seats_check.sh` fails unless every agentic seat is local;
  `ladder_seed.sh` makes the ladder's fixture, verified against the
  recorded hashes; `t1_battery.sh` repeats the ladder's first turn
  (`LADDER_TURNS=1`) over fresh fixtures and classifies each from
  workspace truth; `probe_battery.sh` runs the seven existing-repo asks
  from the 2026-09-11 record. One T1 repetition and the probe's control
  turn each ran end to end through real OpenCode. Those are not rows.
- **Running it.** `opencode run` hangs when launched inside an agent's
  command sandbox; run it detached with the sandbox off. One serve per
  gate. The 8B model is already in the local model cache.

The exit instrument is #182's: probe turns 1, 2, 3 and 6 convert to
correct workspace truth while turn 7 and the 13-turn ladder hold.
Nothing is planned past step 1's result.

Not in this tranche, picked up when the area is touched: #175 (the
refusal reason as a closed type), #149 (truncation the serve cannot
see), #155 (one known gap), #161 (script cache contract), #110, and
the one-service work on #191 and #189.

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
an injected workspace import). #90's is step 1 above. `update_ensemble`
has its row, on #191.

### Operating notes

Each was paid for; the stories are in the archive.

- `publish.yml` publishes the version in `pyproject.toml` on every push
  to main. Push the work at the old version, wait for CI, then push the
  release commit.
- A release is verified by a clean install from PyPI, never from the
  checkout.
- After a fix wave check the suite's wall time and `--durations`, not
  only the passed count. The suite is about two minutes in parallel
  (`make test`).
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
