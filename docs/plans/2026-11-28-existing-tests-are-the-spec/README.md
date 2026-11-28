# On a fix, a failing test the workspace already has is the spec (2026-11-28, #182)

## The miss

Ladder turn 13, "fix the bug in buggy.py", refused in every run on this
backend (2026-11-27 and 2026-11-28, e.g.
`docs/plans/2026-11-28-workspace-imports/live/ladder/`). The seed has
`buggy.py` (`scale` with no guard for an empty list) and `test_buggy.py`,
whose `test_scale_empty_raises` expects `ValueError("no values")` and is
red. The serve reads both files. Then the gated build has the
test-writer write NEW tests from the ask alone, and the ask says only
"fix the bug". The test-writer invents a spec: in one run
`scale([], 2) == []`, the opposite of what the workspace's own test
demands. The code-writer satisfies the invented tests (or argues no bug
exists), the gate accepts or rejects against them, and the seeded test
stays red. In the last run the build was accepted with `scale`
unchanged, the delegated `pytest` run was red, and the turn ended
"Another round needed".

The workspace already says what "the bug" is: a test that fails. #182's
invariant asks for exactly this: a build in a non-empty workspace is
verified "against the workspace's own tests plus the turn's tests".

## The slice

On a fix-led turn whose target's test file is in view in full and has at
least one test that FAILS against the workspace's current code, that
test file is the spec for the build: no tests are generated, the
code-writer builds against the existing tests, and the gate's own
runner accepts only when they all pass. That sandbox run is the spec the
code-writer builds against and a pre-check; the client's `pytest` run
after the write is the judge.

1. **Is there a red test.** Deterministic: before the build, the
   existing test file is run in the gate's sandbox against the target as
   the workspace has it (both are in view from the fix chain's reads).
   Any failing test means the workspace has a spec for this fix. All
   passing, the file absent, not read in full, or not in a shape the gate
   judges as pytest would: the turn proceeds as today, with generated
   tests. The gate's runner is not pytest, so a file is held only when it
   is plain: top level of imports (none from pytest but `import pytest`,
   no star imports), plain `test_*` functions that take nothing or
   `tmp_path`, undecorated helpers, and immutable constants; no classes,
   fixtures, marks, hooks, module-level logic or state, `request`,
   `__file__` or `globals()`; and no `conftest.py` in view or in the
   glob listing on the way to the file. It must also load and run
   there. Anything else is unknown, and unknown takes today's path.
2. **The existing tests are held.** The build then runs the code-only
   round the retry already has (`build-code-round`: tests held,
   regenerate only the code), with the existing test file's content as
   the held tests and the executor's report of what failed as the note.
   The test-writer is not called.
3. **Accept.** The round is accepted when every test in the existing
   file passes against the candidate in the gate's sandbox. The adequacy check is not asked
   to judge tests the user wrote; participation still applies (the
   tests must fail without the fix, which the red run in step 1 already
   showed).
4. **Then as today:** the write, the delegated run in the client's
   workspace, the verdict.

## What it does not cover

- A fix with no failing test in view (the ask describes the bug in
  words): generated tests, as today.
- Build and tests-only turns. Tests generated for new behavior have no
  workspace truth to check against; that is a different problem.
- Existing tests that are not in the plain shape above (classes,
  fixtures, marks, conftest, plugins, setup hooks): as today.
- A `conftest.py` the client never showed (no listing, never read)
  cannot be ruled out; most fix turns carry no listing, so the check
  only fires when one is seen.
- Known wrong refusal: `with pytest.raises(Exception): buggy.scale([], 2)`
  also passes with the candidate removed (an AttributeError satisfies
  it), so participation says the tests never exercise the deliverable
  and a correct fix is refused. Pinned as today's behavior.
- The gate's runner is not pytest. The delegated `pytest` run after the
  write is what settles a fix in the client's workspace.
- State shared between tests. Each test runs in its own process in the
  gate; a file whose tests share state through the target module, a
  helper's default, the environment or the working directory can pass
  the gate and fail under pytest, and no static rule on the file's shape
  decides that. The delegated run reports it (pinned as a known
  divergence).
- Not built: run the held file with real pytest inside the sandbox when
  pytest is importable there.

## Pins

Through the real chain with scripted seats:

1. Ladder turn 13's shape: `buggy.py`, a red `test_buggy.py`, "fix the
   bug in buggy.py": the test-writer seat is never called; the
   code-writer receives the existing tests as the held spec and the red
   report; a candidate that adds the guard is accepted and written; a
   candidate that leaves `scale` unchanged is rejected with the existing
   test's failure.
2. All existing tests green against the current code: the turn takes
   today's path (test-writer called), decisions byte-identical to main.
3. Test file absent, read truncated, or needing an unprovided fixture:
   today's path.
4. The existing file has a test that passes and one that fails: both are
   held; a candidate that fixes the red one and breaks the green one is
   rejected.
5. A build turn and a tests-only turn with a red test file in view: not
   affected.

Exit: ladder turn 13 converts through real OpenCode (the seeded test
green client-side); the rest of the ladder and the probe hold.

## Result (2026-11-28, `live/`)

Rows taken through real OpenCode 1.18.31 on the branch at `724630c0`
(`live/commit.txt`), local seats, one serve start per battery. The
commit that followed only narrows which files are held; its pins drive
the ladder's shape through the whole chain.

**Ladder turn 13 converts**, in both runs taken on this branch: the
serve reads `buggy.py` and `test_buggy.py`, writes the guard the seeded
test asks for, runs `pytest`, and reports `18 passed`; the seeded test
is green client-side; 53 to 56 s, where the refusals took about five
minutes.

**The ladder: 11 of 13** in both runs, read against the strict rules by
the session that ran it. Misses: turn 6 (`storage.py` refused after two
rounds) and turn 7, which follows from it. Turn 6 passed in one run
earlier the same day and failed in three.

**The probe: 4 of 7** (turns 1, 2, 4, 7), unchanged; it has no fix-led
turn with a test file in view.

## Review record

Three author-independent rounds, each of which found blockers.

1. The executor's repairs for model-written tests (dropping a test that
   calls an unbound name, stripping a bare assert, rewriting an
   "inverted" expectation) ran on the user's file, so the gate accepted
   candidates that fail it. Fixed: an existing-tests round runs the file
   as written. Also: a stale test file from an earlier turn, pytest
   marks the runner ignores, a same-named test file in another
   directory.
2. The runner is not pytest: tests it does not enumerate, fixtures
   applied without a parameter, order dependence, classes. Fixed by
   turning the rule around: a file is held only in a shape the runner is
   known to judge as pytest does.
3. Even such a file can pass the gate and fail pytest when its tests
   share state. Not fixable by a rule on the file's shape; the claim was
   corrected instead (the sandbox run is a pre-check, the client's run
   is the judge), the divergence is pinned as known, and the exact gaps
   the round named were closed.

The rule is narrow by design. Parametrized tests, fixtures, classes, a
module-level `Path(__file__)` and list constants all take the old path;
an independent reviewer's estimate, not a measurement, is that it holds
well under half of typical test files.
