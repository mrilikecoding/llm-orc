# An accepted edit says which existing test it breaks

## The failure

Edit battery 2026-12-03, ask o, runs 2 and 3: "Rename TodoStore.complete in
todo/storage.py to mark_done, so that complete no longer exists, and update
every caller, including the tests." The serve read only `todo/storage.py`,
the round's tests called `mark_done` and passed, and the reply was "Wrote
todo/storage.py." `tests/test_storage.py::test_complete_marks_done` still
called `complete`, so the repository's own suite was red afterwards. It is
the only one of 45 scored turns that left the workspace worse than it found
it, and the reply did not say so.

Why: the gate's workspace holds only files the serve read. The ask names one
file and is not fix-led, so no test file was requested (`_target_test_file`
reads one only for a fix verb, and the listing that shows where it sits is
requested only when the target imports beyond the standard library).

## The outcome: a notice, not a refusal

A first version refused the turn. Review showed that was wrong: a behavior
change the user asked for ("Change TodoStore.add so it strips whitespace")
usually breaks a test that pins the old behavior, so a refusal rejects a
common, correct ask; and on the rename, the refusal fed round 2 with the new
name's tests held, which the alias-keeping wrong answer (`complete` kept,
`mark_done` added) passes. The decision (practitioner): the serve writes the
file and says which existing test now fails. The check judges nothing and
causes no retry: the verdict, the held tests and the retry note are what they
were before it.

## The rule

1. **Which tests.** The test files in the conversation in a place
   `accepted_test_places` allows for the target (beside it, `tests/` beside
   it, root `tests/`, root `tests/` mirror of its package path). Not every
   test that imports the module.
2. **How the serve gets them** (`classify.py`). When a non-fix-led edit of an
   existing `.py` file has its target in view, no listing in view and no
   `test_<stem>.py` of it in view, it asks for the listing
   (`_import_listing_stem`, `wants_tests`). When a complete listing shows
   exactly one test file in an accepted place, it is read in the same batch
   as the other reads (`_target_test_file`). A fix-led turn asks for nothing
   new: it keeps its bare-name read (`test_<stem>.py` beside the root) and
   its listed read where a listing already exists.
3. **The check** (`existing_tests_check.py`, node `existing_check` in the
   three build rounds, after `accept_gate`). It runs only on a round the gate
   accepted, for an edit of a known file (`prior_status` known), never for an
   existing-tests round, and for fix-led and other edits alike when the test
   file is in view. The test files run under real pytest with the sandbox's
   own empty configuration and no plugins (as `whole_file_run` does): on the
   candidate, and only if something fails there, again on the file as it was.
   A test that fails on the candidate and did not fail before is a
   regression. A test already failing before is not counted.
4. **How it reaches the reply.** The node's answer is copied by
   `build_gated_envelope.py` onto the diagnostics of an accepted round
   (`existing_tests`: kind, then tokens), passed on by `shape.py` and
   `form_gate.py`, and `emit.py` adds one sentence to the same `preamble` the
   edit gate's new-names note uses, ahead of the write call in the same
   assistant message. The client's confirmation of the write then gets the
   usual "Wrote <path>." So the reader sees the notice first and "Wrote
   <path>." after it.

## The notice texts

- Regression: `<id> passes on the file as it is and fails with this change.`
  The wording is true whether or not the client applies the write, since the
  notice is sent ahead of it. For several: `<a> and <b> pass on the file as it
  is and fail with this change.`, then `<a>, <b> and <c> ...`, then `<a>, <b>,
  <c> and N more ...`. An id is `tests/test_storage.py::test_complete_marks_done`.
  A file that no longer loads: `<file> loads on the file as it is and fails to
  load with this change.`
- Could not check: `The existing tests in <test file> could not be checked
  against this change.` When the run gives no verdict (timeout after the
  bound below, pytest not runnable, output that does not parse), when the
  check node itself crashes or times out (the envelope reads a dead node as
  could not check, with `(a test file)`), when the
  latest read of the test file was cut, or when every test fails or errors on
  the file as it was: a fixture from a `conftest.py` that was not read, a
  `src` layout the sandbox cannot import, a plugin fixture, a file that does
  not load. The check can then see nothing, and it says so.
- Nothing to say: no regression and at least one test passed before; a test
  file with no tests; no test file in view.

Tokens are ASCII paths (up to 100 characters) and identifier test names (up
to 60); anything else becomes `(a test file)` or `(a test)`, a parametrize
suffix is dropped, and `emit.py` checks every token again, so no text of the
code under test reaches the wire. Three tests are named at most.

## Fix-led turns

The check runs on a fix-led edit when its test file is in view (the flat
`test_<stem>.py` read, or a listed one). The notice comes before the write and
the client's `pytest` run after the write is asked for as before and reports
for itself: both can appear, in that order, and neither replaces the other.
The notice is what the gate saw before writing; the run is what the
repository does after it.

## The cost

- A non-fix-led edit whose ask carries an existing-file verb (`update`,
  `change`, `refactor`, `existing`, ...) and whose target imports only the
  standard library goes from read, build to read, glob, read, build: two more
  client round trips, about 2 s of serve time each (classify turns measured at
  1.7 to 2.1 s median in the battery) plus the client's tool time.
- An ask that already gets the listing first (`Add ...`) reads the test file
  in the same batch as the target: no extra round trip. A target with no test
  file in the listing costs the glob and nothing else.
- The seats see more for the asks that did not read it before: the listing,
  the import section when the target imports from the workspace, and the test
  file (about 700 characters for asks a, l and o of the battery).
- The check: one pytest run on an accepted round with a test file in view, a
  second only when the candidate fails something. Each run is bounded by the
  executor's aggregate budget (45 s), so the node waits at most 90 s and then
  the notice says the tests could not be checked.

## What the check does not see

- A listing is capped at 50 paths. In a repository with more than 50 Python
  files the listing is cut, which is the normal case there, so no test file is
  placed, none is read and the check does not run; no notice is made, as
  today. The same holds for two test files in accepted places, a failed read
  of the listed path and a test file outside the accepted places.
- The check runs the target's own test file, one file; tests elsewhere and
  state only a whole-suite run shows are not seen.
- A `src` layout, a `conftest.py` fixture not read, or a plugin fixture makes
  every test fail before, which the notice reports as "could not be checked".
- Pytest runs with an empty configuration in the serve's interpreter (a
  released install has pytest since v0.27.0).
- A turn that ends with "Wrote <path>." and is not fix-led runs nothing
  after the write, so for those the notice and the sandbox run here are all
  that exists; the client's own run is not a judge there.
- The turn still cannot update the test: that needs a round that ships
  several files.
- The notice does not judge the ask: a candidate that keeps `complete` beside
  `mark_done` breaks nothing and gets no notice.

## Replay on the recorded rounds

62 distinct gated build rounds from battery runs 1 to 3, each rerun through the
real scripts before and after, with the seed's `tests/test_storage.py` added to
the round input where the new rule reads it. No model calls. This replay was
taken with the first version (refusal); the gate verdict is now unchanged for
every round, so the verdict columns are those of "before", and the two ask o
rounds (run 2, run 3) now carry the notice and are written.

- Before reproduces the recorded verdict on all 62 (23 accepted, 39 refused).
- Every accepted round of the seven kinds that pass today (add a method,
  remove, change a behavior, optional parameter, edit plus tests, new module,
  refactor), 3 runs each, is still accepted and produced no regression.

## Tests that changed

- `test_serving_classify.py`: three named-destination tests whose listing also
  shows `tests/test_storage.py` now expect that file in the same read batch;
  two whose context held only the target now also hold a test file, so the new
  glob does not apply and their point (no glob, no re-read) stands.
- `test_serving_fix_test_read.py`: "Add a remove method" left the list of
  turns that read no test file; the new behavior is pinned in
  `test_serving_edit_test_read.py`.
- `test_code_first_loop.py`: the node lists gain `existing_check`.
- `test_serving_companion_chain.py`: one test's message list gains a glob
  result.
