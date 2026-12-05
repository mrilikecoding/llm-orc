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

## State (2026-12-02)

**Ranked index:** the GitHub project "llm-orc kanban"
(https://github.com/users/mrilikecoding/projects/2). THIS DOCUMENT
GOVERNS; the board is its index. Moving a card to Done closes its issue
(a board automation), so a card goes to Done when the work is pushed,
and sits at "In review" while it is merged only locally. Pushing is
gated per push.

**Archives.** The State section as it stood before this rewrite
(2026-11-25 through 2026-12-02: the re-baseline, the T1 diagnosis, the
daily-driver slices, the edit-shapes measurement, the two engine
spikes, the client-effect slice, and four sessions' handoff blocks) is
frozen verbatim in `docs/serving-roadmap-archive-2026-12-02.md`. The
one before it, 2026-09-11 through 2026-11-25, is in
`docs/serving-roadmap-archive-2026-11-25.md`. Read an archive when a
plan note or an issue cites a row from it; do not read it on entry.

### Where things stand

- **Nothing is running, nothing is uncommitted.** No worktrees exist;
  every branch is kept. Check `git status -sb` against `origin/main`.
- **Released and deployed:** v0.30.0 (2026-12-02; PyPI, GitHub release,
  tap formula; verified by a clean install; the remote host's `/health`
  reports 0.30.0; no build or run turn exercised there). One fix is on
  main after it (`85b3dde0`, the ensemble file search survives a
  directory that vanishes under it).
- **What the last three releases carry** (detail in the changelog and
  the 2026-12-02 archive):
  - v0.28.0: an edit of a file the gate knows whole runs a code-first
    round (`docs/plans/2026-11-30-code-first-edit-round/`); a build
    that only adds names the ask did not mention ships with a sentence
    saying so (`docs/plans/2026-11-30-edit-gate-new-names/`).
  - v0.29.0: a failed model seat still ends a build round in a refusal
    and a retry (`docs/plans/2026-11-30-failed-seat-envelope/`);
    `when:` and `until:` predicates support `and` and refuse what they
    cannot read (grammar in `docs/architecture.md`, "Predicates").
  - v0.30.0: a client call is an engine node, first slice
    (`docs/plans/2026-12-01-client-effect-slice/`; node kind and
    registry in `docs/architecture.md`). `client: run` asks the client
    to run a command from a closed registry (`pytest`, `ruff check`),
    finds its answer in the turn's history by a deterministic id, and
    suspends the nodes after it. Suspension crosses `dispatch:`, child
    ensembles and fan-out; a loop body with a client node is refused.
    First flow: `run-command`.
- **Releases go out at milestones** (practitioner, 2026-12-02), not per
  slice.
- **Latest live rows** (real client, local seats):

  | tree | T1 | ladder (of 13) | probe (of 7) | scoring |
  |---|---|---|---|---|
  | v0.26.1 | | 11, 11, 12 | 3 (asks 1, 4, 7) | independent |
  | v0.27.0 (`07f203bb`) | 5 of 5 | 11, 11, 11 | 3 (1, 4, 7) | independent, strict turn-7 oracle |
  | v0.28.0 (`e9070ee3`) | 4 of 5 | 12, 10, 13 | 3 (1, 4, 7) | independent; shipped wrong 3 of 29 |
  | v0.30.0 (`68c6d92b`) | | 13 turns as before | 5 (1, 3, 4, 5, 7) | from transcripts, NOT independent; ask 3 by sampling |
  | main `02198a5e` (memo, targets seat) | | 12 | 4 (1, 4, 5, 7) | independent; nothing shipped wrong |

  The comparators went 7 of 7 on the probe on 2026-09-11 and have not
  been rerun. Records are under `/Users/Shared/llm-orc-runs/`.
- **Why the probe's remaining asks miss:** ask 2, the method is already
  there and the reply declines instead of saying so; ask 3, the
  generated tests call the existing CLI wrongly (it passes by sampling
  about one run in three); ask 6, three files in one deliverable that
  does not parse, so it needs a round that delivers several files.
  These are on #182.
- **Open issues:** 34. The main line (client effects, the memo, flows
  as shapes) is recorded on #130; what the records say about retries is
  on #119.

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
(make a virtual environment, install the test runner, run the suite)
through the client. Two things differ from a frontier harness and are
the design work: a refused candidate must not land in the working tree,
so candidates are tested in a scratch copy on the client side before
the write; and no model-written text reaches a shell, so environment
setup and runs come from a registry of closed command templates (#124).
The serve-side sandbox stays as a fast first check.

**The main line is the client-effect primitive (practitioner,
2026-12-01).** Where the code stands against the principle: the seat
axis composes (a seat's tier is one line of YAML); the flow within a
turn mostly does not. Every multi-step flow except `run-command` is a
state machine in `chain_plan.py` plus inference in `classify.py`; seats
read one rendered text block that each consumer parses again; the spec
source and the verifier are wired into routes.

### How the work is run (agreed 2026-12-02)

Three unmerged branches (about 4,000 lines, each reviewed) converted
nothing live, and the numbers that would have stopped them were
computed afterwards. So:

- **Rates before building.** Before a gate, retry or routing change is
  built, read two numbers from the round records: how often the
  situation occurs, and how often the change would flip the outcome
  when it does. If the product is under about one turn per ladder, do
  not build it.
  Read them on the gate that is about to change (`rates --since`):
  a rate pooled over commits sent a three-hour experiment after a loss
  an earlier fix had already closed.
- **Three tiers of evidence, each filtering for the next.** Replay on
  recorded rounds (seconds, no model). Seat-level reruns on recorded
  inputs at about 30 calls a shape, judged by an oracle (no client).
  The live multi-turn run through the real client, only for what
  survived. The first two can reject a change and never approve one: a
  seat-level A/B passed a change that then broke T1 live.
- **Review after the first live run** for a change whose value is not
  yet shown. Review gates the merge; the measurement decides whether
  there is anything to merge.
- **Two tracks.** The engine track works on stubs and a fake client
  with targeted tests and needs the rig only for its final live check.
  The measurement track owns the rig. Before trusting a scored run
  taken while both are active, compare the first battery's turn times
  with the solo rows.

### Next tranche

**Track A, engine: the memo for model nodes** (design note:
`docs/plans/2026-12-02-model-node-memo/README.md`).
- Why: under replay a model node re-runs on every request of a turn,
  and a sampled model does not repeat itself, so nothing with a model
  call upstream of a client effect could be built.
- **Engine half: on main (`a9145da9`), not released.** A caller attaches
  a memo with an opaque scope; a model node then returns one result for
  every run of that scope. The key is the scope, the node path, the
  text the node is given, and its config with the profile and fallback
  profiles folded in the way the model factory folds them. A hit spends
  no tokens, keeps the original prompt count for the truncation check,
  and is marked in the dispatcher event and the node timing rows. Not
  stored: a failure, an empty reply, a reply cut off at the token
  limit. Nothing attaches a memo yet. Three independent review rounds;
  52 of 54 mutants fail a test, the two that pass are recorded as
  harmless.
- **With it (`4fb2f6c8`):** a reply with no content now fails the seat.
  The OpenAI-compatible client used to hand the word "None" to every
  reader as an answer. Every local seat goes through that client. Not
  checked live: what the local backend sends when a thinking model
  spends its whole token limit on reasoning.
- **Decided 2026-12-02: the serve's scope is a nonce for the turn.** The
  first design used the turn salt; review showed it is the same for any
  conversation that asks the same thing at the same position, so a new
  session would replay an old sample, and the session id does not fix
  that (with no `user` field it is a digest of the first message). The
  serve draws a random nonce on the first request of a turn, embeds it
  in every effect call id, and reads it back from those ids on later
  requests. This changes the effect id format released in v0.30.0.
- **Serving half, slice 1: on main (`0b03eeb6`), not released.** Effect
  call ids are `call_fx`, a 12-hex nonce, then a 20-hex digest (39
  characters). The serve reads the nonce only from assistant tool calls
  after the turn boundary; none means a new one; two different ones or
  a malformed id end the turn with the unmatched text. The memo is
  attached to every serve run with the scope `nonce:self-read round`
  (the self-read loop runs the serve up to four times a request and one
  node reads the same input each round), under `memo/` in the state
  directory, pruned at startup. One independent review round and a fix
  wave. Not checked live: that the real client returns 39-character ids
  (recorded traffic shows only the old 31).
- **Serving half, slice 2: on main (`e1a511de`), not released.** In
  `run-command` a model seat (the 1.7B tier) proposes the paths a ruff
  ask names, and a script keeps a path only when it is a token of the
  ask (after dropping `./` and a trailing `/` on both sides) and passes
  the registry's path rule; otherwise the whole project runs as before.
  The script still chooses the command and the refusals; pytest asks
  make no model call. The seat is not asked when a ruff ask also reads
  as the pytest phrasing or holds an exclusion word. One independent
  review round and a fix wave. As built, the seat measurement (102 of
  105 on the oracle, no wrong target) and the limit that stays (a loose
  word that is both a token and a valid path) are in the design note.
- **Live check 2026-12-02** (real client, local seats, independently
  scored; `/Users/Shared/llm-orc-runs/2026-12-02-memo-live/score.md`):
  the client returned all six 39-character ids unchanged; three memo
  hits, each on the targets seat on the second request of its turn (2
  to 7 s, then 0.001 s), none on a build seat; a ruff ask that names a
  path ran `ruff check todo`. Ladder 12 of 13 with nothing shipped
  wrong; probe 4 of 7 (asks 1, 4, 5, 7).
- Known gaps: a model node downstream of a `dispatch:` node misses on
  every run (the dispatch result carries timestamps); the memo with
  the real build seat is not measured; entries are pruned only at
  startup; a turn that suspends on a client call leaves the child
  shape's node results out of `execution.json`; a ruff ask's first
  request now takes about 6 s where it made no model call.
- Then, in order: the fix chain as a shape (write effects,
  `key: path`); effects in loops; the edit verified in a client-side
  scratch copy; a second client's tool and argument names. The search
  ensemble's plan, search and expand loop was agreed on 2026-11-29 as a
  second flow from another task class and is not yet placed in this
  order.

**Track B, measurement (owns the rig).**
- **Done 2026-12-02, on main (`409bfeea`): the outcomes table as a
  standing instrument.** `benchmarks/agentic_serving/outcomes.py`
  (`extract`, `tables`, `rates`; how to run them is in that
  directory's README). `rates` answers "how often does this situation
  occur": turns and rounds matching, the share per ladder, turns that
  ended accepted with an interval. Two independent review rounds; no
  wrong number found on the real data. Over all recorded runs: 609
  rounds, 374 live turns, a second round converted 11 of 114. The
  spike's table counted 14 accepted rounds twice through each serve's
  `latest` link, so its 514 rows are 500 and its new-file round-1
  accept rate of 81% is 78%; its 9 of 85 stands. Limits: ask kind is
  inferred for 29 older rows (marked, excludable, one hand-checked row
  was wrong); T1 battery turns land in an `unclassified` traffic
  bucket; the per-ladder share assumes one build request is one ladder
  turn. The table still has only 14 distinct asks, so a wider battery
  comes before any shape router.
- **Done 2026-12-03, and the answer is no: a clean redraw in place of
  the second round is not built.** 160 redraws of recorded refused
  rounds on local seats (`/Users/Shared/llm-orc-runs/2026-12-03-retry-redraw/RESULTS.md`,
  harness on `spike/retry-redraw`).
  - Tests-only asks: on today's gate the retry as built already
    converts 43 of 45 (a clean redraw 45 of 45). The recorded 0 of 9
    came from before the drop rule and the whole-file run.
  - Edits, 8 draws an arm: `complete_todo` clean 2 correct and 1 wrong
    against 0 as built; persist 0 against 1; `storage.py` 7 against 6.
    The edit arms reran the round shape each unit was recorded with.
  - Inputs that failed mostly fail again on a redraw and inputs that
    passed mostly pass again, so a refused turn is mostly a hard input,
    not sampling luck.
  - What the records say once read by request time: since the
    code-first round (requests from 2026-11-30T17), 8 ladders had 4
    two-round turns, 1 converted: 0.5 a ladder, about 0.4 refused after
    two. Round 1 on that tree is accepted 6 to 8 times of 8 on every
    ladder ask. The second round is not where today's loss is, and the
    ladder is close to its ceiling.
  - The numbers this entry replaces were pooled over gates: "a second
    round 1.6 times a ladder" and "11 of 114" count rounds that
    today's gate no longer refuses, and 20 of the 22 retried code-first
    rounds are probe asks 2 and 6, which no retry can convert. A first
    split by run name was wrong too (run names do not sort in the order
    the runs ran); `rates --since` now goes by request time and every
    answer says how many commits it spans.
  - A read of the recorded inputs (`HARD-INPUTS.md` beside the
    results; no model calls; every code-first claim rests on 3 turns).
    On the code-first tree 3 ladder turns of 16 were refused:
    `complete_todo` 2 of 8, persist 1 of 8. For `complete_todo` nothing
    in the input separates refused from accepted: one byte-identical
    input went 5 accepted and 5 refused, so there the gap is sampling,
    and what differs is the generated tests (tests that contradict each
    other in 6 of 13 refused turns across both eras; dict fixtures for
    a workspace that stores strings). 8 of those 13 refusals discarded
    a candidate the oracle calls correct, all on the tests-first round.
    The one persist refusal comes from turn 6: its `storage.py` fails
    on a bare filename and was accepted anyway. Round 2 holds round 1's
    tests even when the tests caused the refusal: 2 of the 3 held files
    on the code-first tree cannot be passed by a natural implementation,
    and the held round dropped `add_todo` in 7 of 13 refused turns.
  - So one defect is named and not built: do not hold the tests when
    the tests are what failed. On the ladder it is worth about a
    quarter of a turn; the ladder has two edit asks, so its rate says
    little about a battery of edits.
- **Done 2026-12-03, on main (`61b88dfe`): the edit battery, version
  0.** Fifteen independent single-turn asks on the probe's `todo`
  package (the workspace is reset to the seed before each ask), each
  judged by a hidden test that is never in the workspace, scored into
  closed classes (`benchmarks/agentic_serving/edit_battery.sh`,
  `edit_score.py`, how to run in that directory's README). Each oracle
  was validated against a reference, the untouched seed, wrong
  solutions and alternate correct ones; two independent review rounds
  found three wrong solutions that scored correct and two correct ones
  that scored wrong, all fixed. About 50 minutes a run.
  - **Three runs on main `4c5da80b`** (real client, local seats;
    `/Users/Shared/llm-orc-runs/2026-12-03-edit-battery/`): 7 of 15 in
    every run, the same seven.

    | kind of ask | runs 1, 2, 3 | what happened |
    |---|---|---|
    | add a method; the probe's `remove`; change a method's behavior; an optional parameter; an edit plus tests; a new module with tests; a refactor | correct, 21 of 21 | about two minutes each |
    | fix a planted bug that has a failing test | refused x3 | 35 s, no tool call: the ask names the test, not a file |
    | add a CLI command | refused x3 | "tests did not pass" (the probe's ask 3) |
    | a change across two files; across three (the probe's ask 6) | refused x3 each | "tests did not pass" |
    | something that already exists | no change x3 | "the build left storage.py exactly as it was, so there is no change to accept" |
    | a README section | refused x3 | no tool call; a gated build is run for a markdown edit |
    | a `pyproject.toml` entry | refused x3 | reads only Python files, never the file asked about |
    | rename a method with its callers and tests | refused, then SHIPPED WRONG x2 | see below |

  - **A comparator row (2026-12-04).** The same fifteen asks through a
    frontier model in a general coding-agent harness, one fresh
    subagent an ask, scored by the same scorer and oracles: 15 of 15,
    nothing shipped wrong, 10 to 42 s an ask (357 s in all, against
    about 2,900 s for the serve). Not sandboxed, one run, and the
    agents inherited this project's test-first instructions (the
    confound on #141).
    `/Users/Shared/llm-orc-runs/2026-12-04-edit-battery-comparator/`.
    So on this battery the distance to the comparator is 8 asks of 15,
    and about a factor of eight in time on the asks the serve passes.
    The smallest hosted model of the same family, run the same way:
    15 of 15, 11 to 35 s an ask (`run-haiku-1` beside the first). So
    both ends of that family clear the battery; the serve's 8 misses
    are kinds of ask it has no working route for, not asks that need a
    large model. The scorer first read that run's "already there"
    reply as no (its sentence split broke on the dot in a file name and
    its negation rule skipped whole sentences); fixed and pinned on the
    two recorded replies, and the serve's three runs score the same
    under the fixed rule.
  - **The seat models used bare (2026-12-04).** The same client pointed
    straight at the local model server, no serve
    (`/Users/Shared/llm-orc-runs/2026-12-04-raw-local-arms/`, one run
    each):

    | arm | right | shipped wrong | timed out | refused or no change |
    |---|---|---|---|---|
    | 8B bare | 5 | 8 | 2 | 0 |
    | 14B bare | 6 | 6 | 2 | 1 |
    | the serve (three runs) | 7 | 0 to 1 | 0 | 7 to 8 |
    | hosted, smallest and largest | 15 | 0 | 0 | 0 |

    Bare, the models write something and say it is done, and it is
    wrong 40 to 55 percent of the time; the 8B's two timeouts are 20
    and 23 edits of one file. On the same models the serve is right at
    least as often, two to four times faster, and almost never ships
    wrong: that is what the gate buys. What the bare models have and
    the serve lacks is reach: between them they got the README edit,
    "already there" and the rename right. So the base is right and the
    gap is routes.
  - **Agreed with the practitioner (2026-12-04):** comparator rows on
    this battery come from subagents on the hosted subscription and
    need no separate go, and they stay rough (no sandbox, the
    instruction-file confound, a different harness) until the serve is
    within a turn or two of the comparator. Paid API runs keep their
    gate.
  - **A shipped-wrong the ladder never showed.** On "rename
    TodoStore.complete to mark_done ... and update every caller,
    including the tests" the serve renamed the method in
    `todo/storage.py`, never read `tests/test_storage.py`, and replied
    "Wrote todo/storage.py." The repository's own suite is red after
    the turn (the test still calls `complete`). 2 of 2 on the final
    wording. The gate accepted an edit without running the existing
    tests that use the changed file, and the reply does not say so.
  - **What it shows.** One shape works: an edit or an addition inside
    one Python file. Every other kind fails the same way every run, so
    these are not sampling misses. Seven kinds share one reply a user
    cannot act on ("Another round needed: tests did not pass"), over
    at least four causes: the right file is never opened; the change
    spans files; the test-writer miscalls the CLI; "already there" is
    treated as a failed build.
  - Limits: one small repository in one domain, Python, single-turn
    asks, small files. Not yet in it: a large file, an ask that names
    no file, a run-heavy task, a follow-up in the same session.
- **Direction (practitioner, 2026-12-04): move coarsely while far from
  parity.** At 7 of 15 against 15 of 15 the question is which
  architecture to invest in, not which failure to tune. What the work
  is for, in his words: tasks "decomposed into a combination of
  probabilistic LLM calls and deterministic other calls", bounded and
  human-centered, on local models; free-running parity stays the
  horizon and decomposition is the route; "an ensemble that is capable
  of creating other ensembles"; the classical AI structures with
  language models where the knowledge was missing. So: candidate
  architectures are built as cheap declarative spikes, each a serving
  project of its own, one battery run each, read by kind of ask; the
  careful process (independent review, mutants) is for what merges
  after one wins. Candidates from a research pass (sources in the
  session's record; most are preprints on issue fixing): a seat picks
  the files from a closed list or answers "no change needed", each
  file gets a bounded gated edit, the tests run through the client
  (problem reduction plus generate and test; first to build); a
  planner that emits typed steps dispatched by kind (means-ends);
  specialist models in the seats. Each is to be tried on a second task
  class too (the search session's research map). Items 2 to 4 below
  are paused until the bench says which shape to invest in.
- **The order of work the battery set (practitioner agreed
  2026-12-04).** Each change gets a battery run after it.
  1. **Done, on main:** an edit that passes its own round and breaks
     an existing test is written, and the reply says which existing
     test fails with it ("<test> passes on the file as it is and fails
     with this change."; "could not be checked" when the check can see
     nothing; `docs/plans/2026-12-03-edit-keeps-existing-tests/`). The first version
     refused; review showed that refuses any behavior change a test
     pins, and that the retry then steers the rename toward keeping
     the old name, which contradicts the ask. Known bounds: only the
     target's own test file is run; the listing is capped at 50 paths,
     so on a repository with more Python files than that the check does
     not run.
  2. A round that delivers several files, first for an ask that names
     them (design, replay and slices:
     `docs/plans/2026-12-03-multi-file-round/README.md`). The replay
     showed the code-writer already writes one labelled block per file
     and the serve's extraction joins them; split by label and gated
     together, the two-file ask's recorded first draws are accepted 3
     of 3 with no wrong accept. Write effects are not needed for it.
  3. Then the target's test file joins the set when a change breaks it
     (what the rename needs), then a seat that proposes the files when
     the ask names none.
  4. Deferred: two decisions that need a closed-form seat, below.
- **Parked 2026-12-04, not merged: `fix/already-there-and-test-target`**
  (plan notes on the branch). Both halves read the user's meaning out
  of the ask's words, and review stopped both:
  - "Already there": when the candidate equals the file and the round's
    tests pass, the reply said the asked-for name is already in the
    file. Driven through the real chain it said so for a refactor ask,
    "add a retry to complete(...)", "make complete() also log", a
    method asked for in another class, and an edit-plus-tests ask whose
    tests half was dropped. Today's reply ("the build left storage.py
    exactly as it was") is true and stays.
  - A fix ask that names a failing test: the route worked for the
    battery's ask, but it widened the fix-verb reading for every ask
    ("Add remove... Add tests for it... Fix anything that breaks." lost
    its method and shipped only tests), rewrote the source when the ask
    said to fix the test, and triggered on punctuation.
  - What they need instead, each measured at the seat level first with
    the reviewer's asks as the oracle: a seat that fills a closed form
    ({fix the code, change the test, write new tests} for an ask that
    names a test file and no source file; yes or no to "the file
    already does what was asked" after a round that changes nothing and
    passes), with deterministic checks around it. The ruff targets
    seat is the pattern.
- **Two gate weaknesses the replay showed, in the serve as it is**
  (recorded on #84 and #85, not fixed): the gate runs the candidate and
  the round's tests in one namespace, so a test with missing imports
  can pass on names the candidate imports, and the verdict depends on
  which file is treated as the solution; generated tests can write
  fixed paths under the machine's temp directory, because the gate's
  children get a private working directory and no private temp
  directory, and a leftover file changed one recorded verdict.
- A seat bake-off (practitioner agreed 2026-12-02): purpose-trained
  models against the current seats on the recorded inputs, judged by
  the edit-shapes oracles. Test-writer: ReasonFlux-Coder 7B or 14B
  (MIT). Code-writer: Seed-Coder-8B (MIT). Every published number for
  them is self-reported and none is against these seats, so the
  bake-off is the evidence. Later arms, when their area is touched:
  an apply model for whole-file edits (FastApply-1.5B, NextCoder-7B),
  a code-aware embedding for workspace retrieval. Permissive licenses
  only.
- Measured 2026-12-02 by the search ensemble's session, on the remote
  host (CPU only), one topic, 100 model-drafted labels that nobody has
  reviewed; records under `~/.config/llm-orc/evals/source-search/runs/`:
  - Qwen3-Reranker-0.6B as the relevance judge: `/v1/rerank` works
    through the preset (`pooling: rank`) and its scores separate
    (0.906 against 3e-5). AUC 0.944 against 0.958 for the current
    embeddings, at 0.75 s a pair (526 s for 700 pairs). Not usable for
    an interactive hop on that host.
  - Qwen3-Embedding-0.6B: AUC 0.929 against 0.958, and 32.4 s against
    6.4 s per 100 documents. The current embedding model stays.
  - One planner sampled many times against a pool of models, at equal
    sample counts: 15 samples of the 35B planner tie the five-model
    pool (weighted recall 0.514 each). At 9 samples a mix of the 8B,
    14B and 35B reaches 0.514 where the 35B alone reaches 0.36 to
    0.43. The 0.6B and 1.7B add nothing to a pool. So mixing strong
    models gets there with fewer samples, and one loaded planner
    avoids model reloads on a host that holds two models.
  - The serve forwards `/v1/embeddings` and not `/v1/rerank`, so a
    reranker seat is reachable only from a script on the serve's host.
- An oracle for probe ask 6 (a change across several files), so a
  multi-file round can be measured at the seat level before it is
  built.
- After the memo: logit readout over a closed option set on one
  classification seat (command selection is the candidate), with the
  margin as an escalation signal (the pattern in arXiv 2611.32368,
  which tests it only at about 27B). First check that the backend
  exposes the option tokens' log probabilities.

**Parked, each on its branch with a plan note, none merged:**
`feat/build-drop-step` (review: when the ask names a new function
nothing anchors which tests may be dropped),
`feat/retry-regenerates-tests` (fired twice live, converted 0 of 2),
`feat/exit-stderr-in-report` (the argparse reason as a closed form; no
live opportunity in three probe runs), `spike/client-effect-node`,
`spike/engine-2`, `spike/outcomes-graph`, `spike/edit-shapes` (the
oracles the scoring uses:
`git show spike/edit-shapes:spikes/edit_shapes/oracles.py`).

**Open on the daily-driver side, no lever chosen:** a round that
delivers several files (probe ask 6); "already there" as a reply (probe
ask 2); the two wrong ladder turn-2 accepts, which are #128's shape (an
ask that leaves the representation open); a second round rarely
converts (9 of 85 two-round turns; a held round 2 on an edit 1 of 26, a
fresh one 4 of 28, a tests-only retry 0 of 10), so a retry needs a
different shape or seat, not a note (#119); the workspace root is one
level too deep when every listed file sits in one package directory;
the code-writer's three model calls are 80 to 85 percent of a round
(#183 slice B); refusal texts a user cannot act on (#175).

Not in this tranche, picked up when the area is touched: #149
(truncation the serve cannot see), #155 (one known gap), #161 (script
cache contract), #110, the one-service work on #191 and #189, the
hosted-orchestrator baseline row, Pi as second client.

### Working rules paid for (2026-11-27 to 2026-12-02)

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
