# A re-fix needs a failing test that exercises the target (#182)

## The harm
A fix-led turn ("update todo.py to persist todos using storage.py") ran the
gated build, then the fix-cont chain ran `pytest -q`. The only failing test
was `test_buggy.py::test_scale_empty_raises`, a seeded red test for
`buggy.py`. The run was "localized" (1 failed, 8 passed), so the chain took
the one-round re-fix, which rewrote `todo.py` and dropped the persistence
the turn had just added. The re-fix's own run passed (the visible tests do
not cover persistence), the broken file was written, and the round cost
about 170 s. Workspace truth afterwards: `todo.py imports storage but no
code references it`.

## Rule
A re-fix rewrites the turn's target only on evidence that a failing test
exercises it. Without evidence the red verdict is terminal and reported as
it is; nothing more is written. Unknown is not evidence.

Evidence, read from the latest `[ran ...]` block and the conversation:
1. a traceback location line (`path/to/file.py:LINE: ErrorName`, column 0
   of the block body) whose path is the target's path, or
2. a `FAILED path/to/test_x.py::test_name - ...` line whose file is in view
   in the conversation, parses with `ast`, and imports the target's module.

Path rule. Pytest prints paths relative to the directory it ran in, and the
serve's own paths (`wrote_path`, in-view paths, read requests) are relative
to the same place or resolved to it. Two relative paths are the same file
only when they are equal after stripping a leading `./`; a suffix is not a
match (`todo/storage.py` is not `storage.py`, `tests/todo.py` is not
`todo.py`). An absolute target has to have a root stripped off it, and only
the root of an established listing is known (a complete listing that could
have shown an `__init__.py`, as for the module map). Under one, the target
takes the root-relative form of the `read` or `wrote` block that names it,
and rule 1 compares that. Otherwise rule 1 finds no evidence (rule 2 and
the read round still apply). The failing-id to in-view match and the
already-attempted-read match use the same equality.

Import rule. Relative imports in the failing test file are resolved against
its own root-relative path: level 1 is its directory, each further level one
directory up; a level that climbs above the root is unknown, not evidence.
An imported dotted name `a.b` names the files `a/b.py` and `a/b/__init__.py`
(`from pkg import name` also counts as `pkg.name`, and a package's parents
count). It is the target when that file path equals the target's
root-relative path, or is a suffix of it under a `/` boundary, so
`todo/storage.py` matches the target `src/todo/storage.py` and `storage.py`
does not match `mystorage.py`. The same suffix rule applies to an absolute
target that could not be placed, against its absolute spelling. The suffix
form also accepts an import of a same-named module in another directory (a
root `todo.py` when the target is `sub/todo.py`); that is the accepted cost
of covering `src` layouts.

An assertion inside a test body is reported against the test file, so rule 1
does not fire for a wrong return value; rule 2 is the usual path.

## The read round
A localized run with no evidence yet, whose `FAILED` ids name test files the
conversation never showed, first asks the client to read them (`need-files`
step in the fix-cont chain, between the run leg and the re-fix). Then:
- the read file imports the target: re-fix (the seat now has the failing
  test's source, which it lacked before);
- it does not import the target, the read failed or was truncated or
  oversize, the file does not parse, or the output has no failing test id:
  terminal red verdict, nothing written.

Bounds: at most `_LOCALIZED_MAX_FAILED` files, each requested once (a file
already in view or already attempted, whatever the outcome, is never
requested again), `.py` paths from `FAILED` ids only, relative, without a
`..` component, a backslash or a leading `~`. No read round once the re-fix has run. Structural shapes
(collection error, all failing, too many failing) never read.

`_failure_shape` returns `unevidenced` for a localized run without evidence;
classify sets `needs_files` from `_refix_reads` for that case. The verdict
text, the build gate and the re-fix ensemble are unchanged.

## Recorded re-fix decisions
| run | ask | target | failing test | in view | now |
|---|---|---|---|---|---|
| imports-live/serve-ladder | fix the bug in buggy.py | buggy.py | test_buggy.py::test_scale_empty_raises | yes, imports buggy | re-fix (unchanged) |
| module-map-live-2/serve-1 | update todo.py to persist todos using storage.py | todo.py | same | no | read test_buggy.py, then terminal |
| module-map-live-2/serve-3 (the harm) | same | todo.py | same | no | read test_buggy.py, then terminal |
| module-map-live-3/serve-1 | same | todo.py | same | no | read test_buggy.py, then terminal |

The three flipped rows cost one read round (test_buggy.py imports buggy, not
todo) instead of a rewrite. Fixtures for the first and third rows are in
`tests/fixtures/serving_recorded/`. The failing-test lines in all four are
`FAILED test_buggy.py::... - Failed: DID NOT RAISE` plus the frame
`test_buggy.py:11: Failed`.

## Left open
- Only `FAILED` ids from the short summary are read. A run without the
  summary has no ids and no read round, so only traceback frames count.
- Rule 1 fires on any column-0 `path:N: ` line naming the target. That
  includes an intermediate frame that only passes through the target, and a
  line a test printed into captured output.
- Rule 2 is per file, not per test: a failing test that does not touch the
  target, in a file that also imports the target, still counts.
- With the failing test file read, the re-fix's own gate runs that whole
  file in place of the smoke check (the existing visible-test design), and
  only the latest `test_*.py` read is used.
- Star imports, `importlib`, conftest fixtures and re-exports are unknown
  after the read, so they end at the red verdict.
- A failing id whose file is outside the root or not `.py` is never read.
- The client's read cap or budget can truncate the read; that is unknown too.
- A red run unrelated to the target ends at the red verdict, with no
  attempt to fix the other module.
- In-view paths other than the target are still placed by the workspace
  reader's guesses (a lone header by its basename, several by their common
  directory). When that root is one level too deep, an in-view test file
  does not equal its failing id, so it is read once more under the id's
  spelling; a relative import in it then resolves against the wrong
  directory and can miss the target. Both end at the red verdict, never at
  a re-fix. This is the workspace root being taken from what is in view.

## Review record
The first build asserted target frames pytest does not print, and dropped
the no-visible-test re-fix. The lead sent it back for the read round. An
independent review of `df9b92c2` approved it with these findings, fixed in
the commit that follows it:
- F1: the path match was a bidirectional suffix match, so frames such as
  `site-packages/requests/utils.py` or `tests/todo.py` matched a target
  `utils.py` or `todo.py` (wrong-accept).
- F3: relative imports and a `src` layout were not recognised, so a failing
  test that one read would have shown to import the target ended at the red
  verdict (wrong-refuse).
- F5: a failing id with a backslash or a leading `~` could be requested.
- Four behaviours were unpinned (the request bound, function-local and `try`
  imports, a test file the serve wrote itself, the exact target of the
  recorded unrelated-red turn) and now have tests.

A second independent review, of that commit, approved it with one narrow
wrong-accept: an absolute target named by a single header was placed by its
basename, so a frame in a root-level file of the same name counted against
it. An absolute target is now placed only under an established listing. It
also found three unpinned behaviours (the placed absolute target, the
directory a relative import starts from, a package import against its
`__init__.py`), which now have tests.

## Live result (2026-11-28, `live/`)

Two exit checks through real OpenCode 1.18.31, local seats, one serve
start per battery, three ladder runs and the probe each:
`live/first-build/` on `df9b92c2` (the rule and the read round, before
the review fixes) and `live/final-head/` on `c746a7e8`. Both scored from
the truth files by an agent that neither wrote the change nor ran it.
Review agents were running test loops on the same machine during the
first check; the second had the machine to itself.

| | First build | Final head |
|---|---|---|
| Ladder (of 13, turn 10 read leniently) | 10, 10, 11 | 12, 10, 10 |
| Re-fix writes | 0 | 0 |
| Reply contradicting the workspace | 0 | 0 |
| Probe (of 7) | 4: turns 1, 2, 4, 7 | 3: turns 1, 2, 4 |

**The rule fired once live, on the final head** (ladder 1, turn 7,
"update todo.py to persist todos using storage.py"): read
`test_todo.py`, one gated build, one write of `todo.py`, `pytest -q`
red with only `test_buggy.py::test_scale_empty_raises`, a read of
`test_buggy.py`, then the verdict "1 failed, 5 passed" as the reply. No
second write. The turn took 143 s; the three earlier runs of this turn
that took the re-fix took 248, 345 and 478 s. Turn 13, the one turn
whose failing test is the target's own, went green on its first write
in all six runs, so no run showed a justified re-fix live; that path
is pinned by the recorded fixture and the endpoint chain tests.

Replaying every recorded request of the first check (93) through
`classify.py` on main and on the final head gives the same decision for
each; the only difference is the step index on turn 13's verdict.

**What this did not fix.** The file that turn 7 shipped in that run is
broken, and was broken as the build gate accepted it: `todo.py` imports
`save_todos` and `load_todos` from `storage`, then defines functions of
the same names that call themselves, and `add_todo` does not persist.
The round's tests passed and were judged adequate; they cannot have
called either function. The ladder's oracle passes it (it counts the
imported names as referenced). The same shape was accepted in
`docs/plans/2026-11-28-module-map/live/before-fix/ladder-3`, and
refused once here (ladder 3: "the tests never exercise the
deliverable"). The re-fix rule removes the second write that made such
a file worse; the wrong accept is the gate's, on #84.

Other misses, none on the fix chain: turn 6 in four of six runs (tests
judged inadequate, a generated test that writes bytes to a text file,
tests and code that disagree about a missing file), turn 7 after it;
turn 8 in three (`ValueError` expected for negative arguments); turn 2
twice; turn 12 once (float equality); probe turn 7 once (a `TypeError`
the ask never mentioned). All are the test-writer's expectations or
the gate's adequacy check.
