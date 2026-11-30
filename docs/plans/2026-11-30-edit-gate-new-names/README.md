# Edit gate: a detector for tests of the change's new names (#84)

Design note, 2026-11-30, from main `878856f0`. It bounds
`docs/plans/2026-11-28-edit-tests-must-fail-without-it/README.md` (section 3):
a test that fails on the prior file only because it refers to a name the
change adds still counts as a failing test. Scripts are in
`.llm-orc/scripts/agentic_serving/`.

## The defect
Three live accepts on "update todo.py to persist todos using storage.py". The
candidate left `add_todo` as it was and added wrappers around `storage.py`. The
tests called the wrappers, so they failed on the old file with an ImportError
and the prior control was satisfied. Nothing persists. Records (run
directories): `2026-11-28-edit-gate-live` serve-1, `2026-11-29-adequacy-live`
serve-3 (round 2), `2026-11-30-whole-file-live` serve-2 (round 2).

## Why it does not refuse
A refusal was built and reviewed. It also refused every correct "add a way to
X" edit whose new function the ask does not spell: ask "update todo.py so I
can mark a todo as done", candidate adds a correct `complete_todo`, honest
tests of it. No deterministic check tells that apart from the wrapper case
(tests that call only the additions). A first version that judged the test
text was wrong both ways (a correct persistence edit imports `json` and reads
the file back; a private `_save` got through). So the control detects and
discloses.

## The detector
On an edit with `prior_status == "known"`, once the prior control has found a
failing test, the same tests run once more on a hybrid file. Every test
passes there: the executor adds `only_additions_tested` to its JSON, the
names sorted, at most 6, each cut to 40 characters. Absent otherwise.
`build_gated_envelope.py` copies it into the diagnostics of an accepted round
only; shape and form_gate pass it on; `emit.py` puts one sentence ahead of
the write (joined with the dropped-tests sentence when both exist):

    Note: this adds load_todos, save_todos to todo.py. Its tests pass with
    only those added, so they show no other change to todo.py.

The sentence claims what the control showed. It does not say the tests check
only the additions (a suite may also test an old function) or that nothing old
changed (an addition can be what fixes an old function). `emit.py` bounds what
it shows whatever arrives: the first 5 names, each cut to 40 characters, then
"and more" when others exist ("this adds f0, f1, f2, f3, f4 and more to
todo.py."). Names appear only when all shown are plain identifiers (else "new
names"); the file is its basename.

**Invariant**: `tests_pass`, `participates`, `participation_reason`,
`participation_kind` and the accept gate's verdict equal main's for every
input. A hybrid that cannot be built, does not load, fails a test, or gives no
verdict (budget spent, unfinished child) reports nothing; the detector never
refuses. A guard around the whole detector (building the hybrid and running
it) turns any `Exception` there, such as a RecursionError from parsing a prior
with a very long expression chain, into no field and the same verdict. Only
the extra control run (time, on the would-accept path) differs. Pinned by
`test_the_verdict_fields_equal_main` (values from main's script).

**Hybrid** (`_hybrid`): the prior's bytes unchanged, a blank line, then the
candidate's top-level additions in candidate order: every `import` and
`from ... import` (not `__future__`), and every def, class or assignment that
binds only names the prior does not bind at module scope (private names
included) and none the ask uses as a whole word. The ask is gather's
`request.ask`, never the requirement (it carries retry notes and seat output).

## Recorded bounds
In each the sentence is simply absent:
- additions inside a module-level `if` or `try`, augmented assignments,
  annotations without a value, `from x import *`
- new methods or attributes on an existing class
- a wrapper named with a word the ask uses
- a hybrid that does not load (an addition needs a name the ask mentions)
- a changed signature on an existing function

## Captures
Under `tests/unit/serving/edit_gate_captures/`: `wholefile_serve2_*`,
`adequacy_serve3_*`, `editgate_serve1_*` (wrappers only, accepted with the
sentence), `persist_common_a_5_*` (`2026-11-29-edit-shapes-2` code-first,
accepted, no sentence), `ladder3_*` (re-export only, accepted with the
sentence). Pinned in `tests/unit/serving/test_serving_edit_gate_detector.py`
through the real scripts.
