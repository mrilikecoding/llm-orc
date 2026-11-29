# On an edit, the round's tests must fail against the file as it was (#84)

Design note, 2026-11-28, main `cbf0e468`. Decision (project owner): on an edit
of an existing file, if every test of the round passes against the file as it
was, the round is refused and the retry regenerates the tests with that
reason. A new file is unaffected. Script paths are under
`.llm-orc/scripts/agentic_serving/`.

## What the earlier record shows
The reverted stricter control was #171 review finding F3 (`7ea431fb`,
2026-08-31), not #184. "#184 mechanism 2" in the docstring
(`accept_executor.py:872-880`) is the later, separate point that the shadow is
written at the target's real nested path. F3 was an offline replay, never a
live refusal: with the stale copy kept at the destination, 14 of 55 recorded
contracts flipped to refuse, two of them live edit turns
(`docs/plans/2026-08-31-171-gate-participation-design.md:212-220`,
`tests/unit/serving/test_serving_gate_participation.py:599`). Their tests and
candidates are not in the repo; transcripts and truth files are:
- `docs/plans/2026-07-14-arm0-runs/arm0-run2/turn-07.jsonl`, "update todo.py
  to persist todos using storage.py". The shipped `todo.py` imports
  `save_todos`/`load_todos` from `storage`, then redefines both to call
  themselves; `truth-07.json` has `oracle.passed=false`. It is the wrong
  accept captured twice today. The prior-copy control refused a broken edit.
- `docs/plans/2026-08-16-138-arm0-calibration/turn-L2.jsonl`, "fix the bugs in
  ledger.py and qty.py". The shipped `ledger.py` adds the empty-list guard
  (ledger oracle true) plus a stray `parse_qty`. F3 says the suite covered only
  what the old file already did (inferred: `balance([3, 4]) == 7`). A correct
  edit with weak tests.

No misplaced prior: both targets were root files, and shadow and workspace
were both keyed by basename then. Had the refusal shipped, the retry held
adequate tests and regenerated only the code (`build_gated_envelope.py` line
83 at `7ea431fb`), so both turns would have refused twice. Today's retry does
the same: in the records run, serve-1 `20261128-204052-079` round 2 holds turn
7's storage-only tests after "the tests never exercise the deliverable" and
refuses again. Under this design L2 is refused once and retried with new
tests; arm0 turn 7 is refused, correctly.

## 1. The before
The sandbox writes the folded workspace (`accept_gather.py:230-231`, last block
per path wins), then the candidate at `target_path or target_file` and at
`solution.py` (`accept_executor.py:786-798`). So the before is
`workspace[shadow key]`, full source, already in the gather echo.
`_prior_body` (`accept_gather.py:149-175`) is not reusable: it counts blocks,
not paths, so a target rendered twice yields "" (probed). Gather emits
`prior_status`:
- known: the shadow key is a workspace key and its latest rendering is whole.
  `[wrote]` (the serve's write) and `[read]` count alike.
- unknown: a later `(truncated)`/`(oversize)`/`(failed)` header for that path
  (as `existing_spec._stale_paths`, `existing_spec.py:119-131`); a glob listing
  names the target with no whole block; or a bare target whose basename
  matches keys in other directories (`accept_gather.py:172-175` refuses that
  guess too).
- new: none of these. A file on disk never listed or read counts as new, as
  today; that clobber hazard is out of scope.

Unknown refuses: "todo.py exists but was not read whole, so the tests cannot
be checked against it". Keeping the empty control there is what ships the
captured shape; re-fix already fails closed on a missing prior
(`refix_envelope.py:221-260`). The retry cannot cure it, which costs one round
(`build-gated.yaml:27`, `max_iterations: 2`).

## 2. The control
Would-accept path only, `prior_status == "known"`, non-empty candidate, not
`existing_tests`: run the same repaired tests once more with the prior's bytes
at both destinations, workspace otherwise unchanged. Prior passes all: refuse
with a new constant reason. Any test fails, or the prior fails to load:
participates. Add it beside `_ablation_reason` at both call sites
(`accept_executor.py:953-957`, TestCase branch `:1001-1006`).

The empty control stays and runs first; it is not subsumed, because a prior
that does not load in the sandbox fails every test, so tests that never touch
the target would pass the prior control. Precedence: empty control's reason,
then the new one.

Budget: a control starts only before `start + budget` (3 x 15 s,
`accept_executor.py:632-646`), else `_ABLATION_BUDGET_REASON` (F2, fail
closed). Worst case about 90 s, under the node's 180 s. A timeout, runner
crash or unreadable output in the prior control is inconclusive and refuses
("the check of the tests against todo.py as it was did not finish"), never
counted as failing: the control runs the suite in one process while the real
run isolates each test (F4, design doc lines 80-90), so a slow suite of
non-distinguishing tests could time out for no reason in the prior. Recorded
bound: an edit whose purpose is to fix a hang always refuses.

## 3. Wrong reasons and indistinguishable edits
An ImportError of a name the prior lacks counts as failing: the test refers to
something new. A flake on the prior would count as participation; same
sandbox and environment as the real run, so the residual is flakiness
(inferred). A removal never reaches this control: `surface_missing` refuses a
dropped public name first (`accept_gate.py:196-198`). A behaviour-preserving
refactor has no distinguishing test and always refuses; the reply says the
tests do not test the change. Turn 7 is not that shape: persistence is
observable through `load_todos` after `add_todo`.

## 4. The retry
`build_gated_envelope.py:179-184` holds whenever tests are adequate. Add
`and executor["participates"]`, so neither participation reason holds tests.
Note, in the style of `:208-213`: `[Previous round rejected: <reason>.
Executor report: all passed. Regenerate the tests: write tests that fail on
todo.py as it was and pass only once the requested change is made.]` No HELD
marker, so `route_round.py:53-55` picks the fresh round. Round 2 is the last.
A diff of added or changed names is a follow-up: it comes from round 1's
candidate, round 2 regenerates the code, and it feeds builder output to the
test-writer (ADR-048 section 3). Known: the test-writer already sees the prior
file in its context. Guessed: whether names would help.

## 5. Routes
- Gated build, new file: the prior control does not apply. The retry after
  "the tests never exercise the deliverable" now regenerates the tests on a
  new file too (no HELD marker), with a note that does not speak of the
  file as it was. Gated build, edit: applies.
- Held code-only round (`build-code-round.yaml`): applies; held tests were
  never checked against the prior. A refusal there ends the turn.
- Code and tests (#123): applies to the code. The companion file keeps its
  bytes and appends the round's tests (`companion_tests.py:409-450`).
- Existing tests as the spec: satisfied by construction, since `_red_report`
  (`existing_spec.py:412-426`) needs a real failure with the target
  unshadowed. Skip the control on `existing_tests` (`accept_executor.py:1087`)
  so a flake cannot discard the user's spec.
- Tests only (`tests_gather.py:57-61`): does not apply (empty code,
  `accept_executor.py:1014`); the tests must pass against unchanged code.
- Re-fix, visible test: satisfied by the client's red run against this turn's
  first write (`af23b5c7`). Smoke-only (`refix_select.py:74-110`) asserts the
  prior's own names, so it passes on the prior by construction; must not
  apply. `refix_select` emits no `prior_status`, so the control stays off.

## 6. Reason and reply
Through `participation_reason` into the composed list (`accept_gate.py:202-206`),
after placement and surface reasons: "the tests pass on todo.py as it was
before this change, so they do not test the change". It names `target_file`,
a basename (`accept_gather.py:228`), never a path (#168). The client sees
"Another round needed: " plus that (`emit.py:119`).

## 7. Offline replay
For each `loop_iterations` round in `serve-N/state/artifacts/serving/*/execution.json`
that accepted, is not `existing_tests`, and whose gather `target_path` is a
`workspace` key: run the executor echo's `tests` (already repaired; do not
repair again) with code = `workspace[target key]`, same workspace,
`target_file`, `target_path`; rerun the candidate too and flag rounds that no
longer reproduce. Map rounds to turns by `requirement`. For each round the rule
refuses, judge the shipped file by calling its functions in a scratch copy:
oracles cover turns 1, 6, 7 only, and turn 7's passes the recursion shape
(`docs/plans/2026-11-28-refix-needs-evidence/README.md:175-176`). Record
limits: the prior is present; a response over 20,000 characters is cut and
will not parse (unreplayable); the run's input is not kept, so "unknown" is
undercounted until gather echoes `prior_status`. So far the run has two
accepted fresh edit rounds (turn 2, serve-1 and serve-3).

## 8. Pins and mutants
1. arm0 turn-7 shape (recursive storage functions, tests call
   `complete_todo`) refuses with the new reason; so do today's two captures.
2. L2 shape refuses with a `balance([3, 4])`-only suite, accepts with a test
   that `balance([])` raises.
3. Additive edit whose tests call the new function accepts.
4. Byte-identical resubmission refuses (inverts
   `test_serving_gate_participation.py:629`; `:605` and
   `test_serving_edit_surface.py:281` invert or gain a test of the change).
5. New file accepts as today.
6. Target listed but unread, or last rendered truncated: unknown reason.
7. Prior control timing out refuses as inconclusive; budget spent gives
   `_ABLATION_BUDGET_REASON`.
8. TestCase-dialect suite gets the same control.
9. Removal edit refuses on surface, not here.
10. Retry after either participation reason carries the note, no HELD marker,
    and round 2 runs the test-writer.
11. Held round whose tests pass on the prior refuses.
12. Existing-tests, write-tests and both re-fix paths: verdicts unchanged.
13. Companion turn editing a file refuses when tests pass on the prior.
14. End to end through the real chain; reason path-free.
Mutants: control dropped from either call site; prior written only to
`solution.py` or only to the shadow; timeout counted as failing; all-pass
replaced by any-pass; unknown treated as new; hold rule ignoring
`participates`; control run on `existing_tests`.

## 9. Open
The F3 turns' tests are not in the repo (L2's are inferred); the other 12 F3
flips are unlabelled. Whether the renderer ever shows one path twice is not
established. F4's granularity bound now covers two controls. Whether
regenerated tests converge in one round on small seats is the live run's
question.

## As built
Where the build differs from the note:
- `prior_status` is read from the latest rendering per path (a later whole
  block after a cut one is known), computed in `accept_gather.py`
  (`_prior_status`). Whether a same-named file in another directory is the
  target follows the established-root rule in the review record (S1, R1):
  under an established listing root only an equal path is the same file
  and a deeper one is another file; with no root, a target that shares a
  tail with a key, a rendering or a listed path is unknown with its own
  reason ("cannot tell whether todo.py is a file already in the
  workspace").
- Section 2's recorded bound "an edit whose purpose is to fix a hang
  always refuses" does not hold. The prior control runs one child per
  test; a child that does not finish is recorded as unfinished and the
  run carries on (only a test that failed stops it), so a later test that
  fails on the file as it was makes the round participate. The edit
  refuses on the unfinished reason only when no other test fails there,
  or on the budget reason when the hung child's timeout (15 s of the 45 s
  budget) leaves too little for the rest.
- The single-process branch (a suite with a `test_*` def nested in a
  class, which is every TestCase suite) runs the prior control the way the
  real run ran, in one process, so a suite whose tests depend on their
  order can still pass there and be refused, or fail there and count.
- The note's "a runner crash is inconclusive" rule was wrong for a test that
  exits. The runner re-raised `SystemExit`, so argparse rejecting a command
  the prior lacks (`sys.exit(2)`) read as a crash, and the prior control
  refused a correct edit that added a CLI subcommand (seven chain tests, all
  the probe repo's `done` command). The re-raise came from the earlier
  `except Exception`; no commit gives a defence for it. Real pytest reports a
  test that exits, with code 2 or 0, as FAILED (`SystemExit: 2`) and keeps
  running; a module that exits at import is an INTERNALERROR. The runner now
  matches: `SystemExit` raised while a test is called is a failed test
  (`test_done: SystemExit: 2`); an exit while the code or tests load, and
  `KeyboardInterrupt`, still end the run. Timeout, a crash that is not a test
  exit, and unreadable output stay inconclusive. This also changes the retry
  note the code-writer gets on such rounds, since the report now names the
  test. Separate commit.
- The hold rule is a separate `elif not participates` branch before the
  `held` branch in `build_gated_envelope.py`, not an extra term in `held`
  (same effect; one place decides).
- Both controls share `_participation_reason`; `_prior_reason` carries the
  unknown, budget, unfinished and verdict cases. The reasons are
  `_PRIOR_PASSES_REASON`, `_PRIOR_UNKNOWN_REASON` and
  `_PRIOR_UNFINISHED_REASON`, all naming the basename.
- Offline replay (section 7) was not run.

Existing tests changed:
- `test_serving_gate_participation.py`: the F3 additive-edit pin (was
  "still accepts" for tests of the unchanged half) now refuses, with a
  sibling that accepts when the tests call the new function; the F3
  byte-identical pin now refuses. Both were the old leniency.
- `test_serving_edit_surface.py`: `test_d_byte_identical_resubmission...`
  now expects the prior reason (surface still kept). `test_f2_moving_a_top_level_assignment...`
  and `test_f7_deleting_a_private_helper...` are behaviour-preserving
  edits and now refuse on the prior reason, the cost the note records;
  their surface assertions are kept.
- `test_serving_empty_deliverable.py::test_a_healthy_build_still_writes`
  resubmitted the stale copy; it now edits a stale prior that the new
  content fixes.
- `test_serving_existing_tests_spec_chain.py::test_a_shape_the_gate_does_not_judge_takes_todays_path`:
  the stand-in candidate equals the prior, so round 1 is refused and the
  test-writer runs twice; both rounds stay fresh.
- `test_serving_fix_test_read_chain.py::test_a_root_test_file_of_another_project_is_not_the_spec`:
  the workspace prior now raises on empty input so the stand-in test fails
  on it and passes on the fix.
- `test_serving_accept_quiet_channel.py::test_7_abnormal_endings...`: the
  `sys.exit(0)` and `sys.exit(1)` endings now report `test_x: SystemExit: N`
  (still never a pass); a pin was added that a forged verdict printed before
  `sys.exit(0)` does not pass.

Identical candidate (added after the offline replay): when the candidate
equals the known prior (trailing whitespace ignored, since gather strips the
prior's body), the prior control is not run; the round refuses with "the
build left <file> exactly as it was, so there is no change to accept"
(precedence: empty control, then this, then the prior control). The executor
echoes `candidate_unchanged: true` and the retry note then tells both seats
the previous round changed nothing and that the code has to move. This
replaces the reason pin 4 asserted; the round still refuses.

Offline replay over 40 recorded rounds (main `cbf0e468`): of 6 accepted
edits the rule refuses 2, one broken edit and one no-op re-ask; four correct
edits are untouched.

## The control
The prior control runs the round's repaired tests against the file as it
was: the workspace's bytes for the target, unchanged, written at the
target and at `solution.py`, the way the real run ran them: one isolated
child per test for function tests, one process for a TestCase suite
(`_prior_reason` in `accept_executor.py`). Nothing is appended to
the file and nothing is installed in it, so the control never changes how
the file as it was behaves. Some test failing there participates; every
test passing refuses. A prior that does not parse or load fails every test
that imports it, so an edit that fixes it participates.

Recorded bound: a test counts as testing the change when it fails on the
file as it was. A test that only refers to something the change adds,
without running it, fails there too, because the name does not exist: an
import of a new name that is never called (`from todo import add_todo,
save_todos` with assertions on `add_todo` only), `callable(new_fn)`,
`hasattr(module_or_class, "new")`, or a bare mention. With such a test in
the suite, an edit whose new code never runs can be accepted. This is the
import-only case the first review demonstrated on the captured recursive
`todo.py`; it is a recorded bound, not a fixed finding. What holds is the
harm this change set out to stop: a suite that does not refer to the
change at all (tests of the old surface only, as in all three captured
rounds and the offline replay's broken edit) passes on the file as it was
and is refused.

Two more cases the same rule lets through, found by the confirmation
review of the stub removal:
- A test that reads the file's text (`open(todo.__file__).read()`,
  `todo.__doc__`) can fail on the file as it was for an edit that changes
  no behaviour, so such an edit can be accepted although a
  behaviour-preserving refactor otherwise refuses.
- The candidate reaches the sandbox after gather's repairs (trimming to
  what parses, injected workspace imports); the prior does not. A model
  that resubmits the file unchanged, where the file uses a workspace name
  without importing it, gets the import injected into the candidate only:
  the candidate then differs from the file as it was, the file as it was
  fails on the missing name, and the round is accepted. The bytes that
  ship do differ and the tests do exercise the difference; the change is
  the gate's repair, not the model's.

Follow-up, not built: decide participation from the candidate's side, by
tracing which lines the edit added or changed and requiring that some
passing test executes one. That needs no modified prior at all.

## What the model seats see that they did not before this change
- On a build whose routed file differs from the file the ask names
  (including an ask that names none), a column-0 line `The file for this
  request: <file>` between the conversation and the module map.
- A multi-line ask: every line after the first is two spaces in. A
  one-line ask composes the same input as before.
- On a re-fix round, the prior code under the prior-code marker with every
  line two spaces in. The re-fix edit seat (`model_edit`, the
  code-generator ensemble in `re-fix.yaml`) receives that round input
  followed by gather's output as a dependency block (`Agent gather:` and
  `refix_gather`'s JSON), whose `prior_code` field holds the prior code
  byte for byte as a JSON string; that block was there before.
- On a held round, the held tests under the HELD marker with every line
  prefixed by two spaces, blank lines included: a blank line, which used
  to be empty, is now two spaces, and a trailing newline in the tests now
  yields a final line of two spaces before the closing fence. On an
  existing-tests round, the workspace's test file is embedded the same way.
- In a retry input, the carried executor report and reject reason with
  every line after the first two spaces in; on an existing-tests round,
  the red report in the existing-tests note the same way.
- Reworded retry notes after a participation refusal: when the previous
  round left the file unchanged, the note says so and asks for code that
  changes it and tests that fail on it as it was; when the tests never use
  the file, it asks for tests that use it (on an edit, also failing on the
  file as it was); when they pass on the file as it was, it says so and
  asks for tests that call what the request adds or changes in the file
  and check what it returns or does (`Regenerate the tests: they pass on
  todo.py as it was. Write tests that call what the request adds or
  changes in todo.py and check what it returns or does.`); when the control did not finish, it says "Regenerate
  the tests."; after an unknown or unplaced prior or a spent budget it ends
  with the executor report and asks for nothing. An existing-tests round's
  retry says the workspace's own tests above are still the spec.

## Review record
An independent review of `36e000ba` blocked it on B1 and B2, with
demonstrated wrong accepts. Found and fixed:
- B1: the selected-block cap dropped whole `[wrote]` blocks silently, so a
  file the serve wrote looked absent and gather called an edit of it new. A
  dropped block now leaves its header with the `(over-budget)` variant
  (`multi_write.fit_write_blocks`); headers have a 1,000-character bound,
  past which one `[more files not shown]` line marks the cut and gather
  calls a target not whole in view unknown unless a complete listing
  settles it. classify already read such a target once before the build;
  that is pinned through the chain. A marked write is not counted as seen
  when the target's imports are chosen for reading.
- B2: gather set `existing_tests` by substring over the round input, which
  carries the held tests and the executor report verbatim, so a comment in
  the model's tests switched the control off; the HELD and request markers
  had the same exposure in route_round, existing_spec and gather. Markers
  now count only as whole column-0 lines, model-written text in a round
  input (held tests, executor report, accept reason) is embedded two
  spaces in, the existing-tests note counts only as the last column-0 line
  before the last HELD marker, and the target is read from the ask alone.
- S1, R1: path identity by string comparison. An absolute ask lost its
  slash, a directory the key lacked made the target new, and a deeper
  same-named listed file refused a new root file. Paths now compare as the
  sandbox places them: equal under an established listing root is the same
  file; with no root a shared tail is "cannot tell whether todo.py is a
  file already in the workspace".
- S2: the prior control ran the whole suite in one process against the bare
  prior, so a suite that only imported a new name, or one whose tests
  depended on order, was accepted. It now runs one isolated child per test
  as the real run does, against the prior plus a stub for each name the
  candidate adds (ablation of the change rather than of the file); a test
  that only imports a new module-level name, or checks only `callable` or
  `hasattr` on it, passes there and does not count (the stubs were removed
  after the fifth round, below, and that case is now a recorded bound under
  "The control"). A prior that does not parse runs as it is: it fails to load, so every test that imports it
  fails there and an edit that fixes it is accepted; tests that never
  import it are refused by the empty control. A candidate that does not
  parse never reaches the controls. Only a control child that did not
  finish, or the budget, is inconclusive.
- Routed destination (found after the review, lead follow-up): a build
  that names no file, routed by classify's discovery to an existing file,
  reached the gate with no target. gather read only the ask, so the
  candidate sat only at `solution.py`, no surface check or prior control
  ran, and `shape` still wrote over the routed file: a suite importing
  `solution` and calling only the file's old function was accepted and
  written, and a correct edit tested through its module was refused. The
  gate took its target from text while the write took it from the routed
  decision. classify now adds one column-0 line, `The file for this
  request: <file>`, between the conversation and the module map whenever a
  build's routed file is not the file the ask names, and gather checks that
  file, falling back to the ask when the line is absent. Seats see that one
  line; every other reader of the round input reads the same with and
  without it.
- N1: the retry note after an empty-control refusal on a new file spoke of
  the file as it was; each note now names its case (`participation_kind`).
- N2: section 5 corrected above.
- N3: an existing-tests round's retry told the seats to regenerate the
  tests and appended a second copy of them; it now keeps the user's tests
  under their one HELD marker and says they are still the spec.

The identical-candidate check ignores trailing whitespace because gather
strips the prior's body; a pin now holds that wording. A re-fix round with
no `prior_status` runs no prior control; a pin now holds that directly.

A second independent review of `c4c4975f` blocked it on B-A and B-B, with
demonstrated wrong accepts, plus S-1, S-2, N-1 to N-5 and four unpinned
mutants. Found and fixed:
- B-A: which names the candidate adds was decided by comparing two AST
  walks, and the stubs were appended to the prior, so a name the prior
  resolved in a way the walk did not see (a star import, a builtin, a
  loop or `with` target) was replaced for the prior's own functions and
  tests of old behaviour counted. The stub block now decides at run time,
  in the module's namespace: a name already bound there, or a builtin,
  keeps what the file resolves. A builtin name the change adds is served
  to importers through the module's `__getattr__`, which the module's own
  code never consults. The helpers live in one function that is deleted
  after it runs. A name the candidate adds only through a star import or
  `globals()` is not in its source and gets no stub, so a test that only
  imports it fails on the file as it was and counts (pinned as a bound).
  (The stub block, and with it the candidate walk, was removed after the
  fifth round, below.)
- S-2: a method or class attribute added to a class of both versions got
  no stub, so `hasattr(Store, "remove")` counted. The block now sets a
  member the prior's class lacks: a method raises when called; a class
  attribute or a property is a value that fails on use, since reading a
  property is already using it. (Removed after the third review, below.)
- B-B: the ask was the one foreign text at column 0 of the round input,
  so a multi-line ask could forge the destination line (the gate checked
  another file and accepted a broken edit) or an existing-tests note with
  a HELD block (the held round ran and the prior control was skipped).
  classify now embeds the ask: its first line follows the request marker
  and every later line is two spaces in, so the seats see a multi-line
  ask's later lines indented; a one-line ask composes the same round
  input as before. The prior code of a re-fix is embedded too, so every
  re-fix round input changes: the seat sees that code two spaces in, as it
  sees every file body. Every reader cuts the round input at the first
  request marker through `split_request`, recovers the ask byte for byte,
  and looks for serve markers only after it. Retry inputs carry the round
  input as it is, so the ask stays embedded once. Earlier user turns were
  already flattened to one role-prefixed line; that is now pinned.
- S-1: embedding was not an exact inverse: a whitespace-only line in held
  tests came back empty, and a form feed, a bare carriage return or
  U+2028 became a line break. Embedding now splits on newline only and
  prefixes every line, and readers remove exactly that prefix. Readers of
  column-0 lines in the round input and the rendering split on newline
  only, so such a character inside embedded text or a rendered path
  starts no line.
- N-1, N-2: the hang bound and the bare-basename bullet are corrected
  under "As built".
- N-4: the retry note after an unknown or unplaced prior or a spent budget
  asked for new tests, which cannot cure any of them; it now ends with the
  executor report.
- N-5: the selected write blocks are bounded at about 4,000 characters of
  whole blocks plus 1,000 characters of bodyless headers plus the one cut
  line.
- Mutants that survived: a constructible class stub (now a test builds a
  new class with no arguments), `stop_at_failure` inverted (the real run's
  report must name every failing test), `held_split` taking the first
  HELD marker and the request split taking the last marker (both helper
  contracts pinned; two column-0 HELD markers cannot reach a round that
  runs, and the first request marker is the serve's).

A third independent review of `447d4405` blocked it on the stubs changing
the prior's own behaviour through member stubs and the module namespace,
with five demonstrated shapes, each accepted with ordinary tests of
behaviour the prior already had: a proxy class whose `__getattr__`
delegation a method stub shadowed; a settings class whose `__getattr__`
a property stub shadowed; a lazy init through `hasattr(self, "_store")`
that a class-level stub made true; a PEP 562 module `__getattr__` serving
`VERSION` that a module-level stub shadowed; and a builtin-named new name
beside a prior module `__getattr__`, where the import-only suite counted.
Fixed by removing member stubs and binding a top-level stub only for a
name the prior neither resolves nor mentions. The first four now refuse; the fifth is a recorded bound. Three mutants on the
member stubs had survived and went with them. A pin was added for a name
the prior star imports and never spells, which only the globals check
keeps.

A fourth independent review of `cd007373` blocked it because stubs bound
in the module's namespace are visible to the file's own namespace scans,
with two demonstrated shapes, each accepted with tests of old behaviour
only: a dispatch-by-name CLI whose `usage()` lists `cmd_*` functions from
`globals()` with their docstrings (a new `cmd_done` stub has none, so
`usage()` raised on the stubbed prior), and a settings module whose
`as_json()` dumps the upper-case names in `globals()` (a new `TIMEOUT`
stub is not JSON serializable). The proposed fix served stubs only through
an installed module `__getattr__`. The fifth round found that a module
hook is itself visible: it is a key in the namespace, so `vars()`, `dir()`
and `inspect.getmembers` of the module list it, and a CLI that lists its
commands through `inspect.getmembers(module, inspect.isfunction)` was
accepted with a test of old behaviour only (demonstrated on `cd007373`
through the builtin-named path). It also found that the runner executes
the code and the tests in one shared namespace, a dict and not a module,
so a module hook never reaches tests that use bare names with no import,
which is the test-writer's usual style; gather's import repair injects
explicit imports only for workspace names the candidate does not define.
After five rounds in which every stub placement was shown to change the
file as it was, the stubs were removed: the control runs the file exactly
as it was, and the import-only case is a recorded bound ("The control").
The pins of stub mechanics (star-import names, statement-bound names,
names the prior mentions, the module `__getattr__` checks, no helper left
on the module) went with it; the shapes of the third and fourth reviews
and the `inspect.getmembers` CLI stay as pins that the control refuses
tests of old behaviour, and one pin checks the control runs the prior's
bytes unchanged.
The retry note after a prior-passes refusal now asks for tests that call
what the request adds or changes, since importing a new name was the
cheapest way to comply with the old wording.

Recorded bounds that remain: a behaviour-preserving refactor refuses (no
test can tell it from the file as it was); an edit that fixes a hang
refuses only when no other test fails on the file as it was; an unknown
before costs the turn after one read; a stale read in view biases toward
accept; a test that only refers to a name the change adds counts ("The
control"); the single-process branch keeps order dependence; the verdict channel is not
a security boundary (#84).

A fifth independent review, of the stub removal (`a1a3d582`): approved,
no blocker. The control's bytes for the prior equal the workspace's, a
self-inspecting prior behaves the same inside the control and outside
it, no verdict moved beyond the recorded bound, and eleven mutants were
killed. It added the two cases listed under "The control" and three
wording nits, fixed in the merge.

## Live result (2026-11-29, `live/final-head/`)

Exit check through real OpenCode 1.18.31 on the merged code
(`a1a3d582`), local seats, one serve start per battery, three ladder
runs and the probe, scored from the truth files by an agent that
neither wrote the change nor ran it. Shipped files were exercised in a
scratch copy, since the ladder's turn 7 oracle passes the shapes this
change is about. Four earlier checks on intermediate heads are under
`/Users/Shared/llm-orc-runs/2026-11-28-edit-gate-live` and
`2026-11-29-edit-gate-live-2` to `-3`; they were not scored.

| | Main before (`cbf0e468`) | Final head |
|---|---|---|
| Ladder (of 13, turn 10 read leniently) | 12, 10, 10 | 11, 10, 11 |
| Shipped broken | 1 (ladder 3, turn 7) | 0 |
| Reply contradicting the workspace | 0 | 0 |
| Probe (of 7) | 5: turns 1, 2, 3, 4, 7 | 3: turns 1, 4, 7 |

Every miss on the final head is a refusal with nothing written.

What the gate did. Thirteen rounds edited an existing file. The six
accepted ones (turn 2 three times, turn 13 three times through the
workspace's own tests) and probe turn 1 shipped correct edits when
exercised; none had tests that only refer to a new name. One round was
refused by this change: probe turn 2, which repeats turn 1's ask in the
same session, shipped the file byte for byte as turn 1 left it and was
answered "the build left storage.py exactly as it was, so there is no
change to accept". `remove()` is on disk and working from turn 1; on
main the same turn rewrote the identical file and said "Wrote
todo/storage.py". Counted by what is on disk the probe is 4.

On one of the unscored intermediate checks (`2026-11-29-edit-gate-live-2`)
the "tests pass on the file as it was" refusal fired on ladder turn 7
with tests that called only `add_todo` and `complete_todo`; it did not
fire on the final head because turn 7 never reached a build there
(below).

What moved and why, none of it through this change's code path:
- Turn 6 (`storage.py`, a new file) was refused in all three ladders,
  both rounds each, as "tests inadequate to verify the requirement": the
  adequacy check found "no value-bearing asserts" in tests of the form
  `loaded = load_todos(path)` then `assert loaded == [...]`. Turn 7 then
  had no `storage.py` to read. The round input for turn 6 has the same
  serve lines on main and on the final head, and neither the adequacy
  check nor the test-writer's prompt is touched by this change. Across
  every check since the module map this turn has passed 14 of 27; on
  main the night before, 3 of 3. This is the adequacy check refusing
  adequate tests, on #84, and the next thing to fix.
- Probe turn 3 (the `done` CLI command) passed once on main and was
  refused here: round 1's candidate dropped `import argparse`, round 2
  caught `KeyError` where its own tests expect it to propagate.
- Ladder turns 2, 8 and 12 each moved by one run in one direction or
  the other on generated tests that expect behaviour the file does not
  have.
