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
code-writer builds against the existing tests, and the gate accepts only
when they all pass.

1. **Is there a red test.** Deterministic: before the build, the
   existing test file is run in the gate's sandbox against the target as
   the workspace has it (both are in view from the fix chain's reads).
   Any failing test means the workspace has a spec for this fix. All
   passing, the file absent, not read in full, or not runnable (it needs
   a fixture the gate does not provide, or does not load): the turn
   proceeds as today, with generated tests.
2. **The existing tests are held.** The build then runs the code-only
   round the retry already has (`build-code-round`: tests held,
   regenerate only the code), with the existing test file's content as
   the held tests and the executor's report of what failed as the note.
   The test-writer is not called.
3. **Accept.** The round is accepted when every test in the existing
   file passes against the candidate. The adequacy check is not asked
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
- Existing tests the sandbox cannot run (fixtures beyond `tmp_path`,
  conftest, plugins): as today.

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
