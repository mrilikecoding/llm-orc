# Serving Roadmap: State section archive, 2026-12-04

The State section of `docs/serving-roadmap.md` as it stood on
2026-12-04, frozen verbatim when the section was rewritten for a
handoff. It covers 2026-12-02 to 2026-12-04: the memo for model nodes
and the turn nonce, the ruff targets seat, the outcomes instrument, the
redraw experiment, the edit battery with its review rounds and first
runs, the comparator and bare-model arms, the multi-file replay, two
parked route fixes, and the practitioner's direction to move coarsely.
Treat it as provenance, not as the plan.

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
