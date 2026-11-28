# Two small levers from the 2026-11-28 rows (#182, #119)

## 1. A fix reads the target's test file where the workspace keeps it

The fix chain reads a bare `test_<stem>.py` beside the target
(`classify._target_test_file`). For `todo/storage.py` the tests live in
`tests/test_storage.py`; the read of `test_storage.py` comes back "file
not found", the workspace's test file is never in view, and the rule
that makes a failing existing test the spec
(`docs/plans/2026-11-28-existing-tests-are-the-spec/`) does not fire on
a package layout.

Change: when a complete workspace listing is in view, the fix chain
reads the `test_<stem>.py` the listing shows in one of the places that
rule already accepts (beside the target, `tests/` beside it, root
`tests/`, root `tests/<package dir>/`); exactly one match is read, two
or none fall back to today's bare read. No listing: today's bare read.
The fix chain does not ask for a listing for this alone.

The rule needs a listing and does not ask for one, so a package module with only standard-library imports and its tests under `tests/` still gets the bare read. A test file is held as the spec only when it imports the target module (`import a.x`, `from a.x import ...`, `from a import x`); a file that imports nothing of the target, or only a same-named module elsewhere, takes today's path.

Exit: a fix-led ask on `todo/storage.py` with a red
`tests/test_storage.py` in a workspace that has been listed holds that
file as the spec and ships the fix.

## 2. Generated tests import the target by the path it has

Ladder turn 6 ("create storage.py with save_todos and load_todos
functions using json") passes one run in four. In failing runs the
test-writer writes `from todo.storage import save_todos`: it sees
`todo.py` in the listing and takes the flat `storage.py` for a member of
a `todo` package. The executor reports `No module named 'todo.storage';
'todo' is not a package` in both rounds; the code is fine.

The serve knows the target's path; the test-writer should not be the
one to decide its import. The executor already repairs model-written
tests before running them (import injection for names the candidate
defines, among others).

Change, in that repair family and only for model-written tests (never
for a held existing test file): an import in the generated tests whose
module does not resolve in the sandbox, and whose last segment is the
target's module name, is rewritten to the target's real dotted module
(`from todo.storage import X` becomes `from storage import X` for a
target `storage.py`; `import todo.storage as s` likewise). An import
that resolves, or whose last segment is not the target's, is left
alone. The rewrite is counted in the executor's output like the other
repairs.

Exit: ladder turn 6 converts in three consecutive runs through real
OpenCode; T1 and the rest of the ladder hold.
