# The seats guess how to import workspace files; tell them (2026-11-28, #119, #182)

## The miss

Ladder turn 6 ("create storage.py with save_todos and load_todos
functions using json") passed one run in four, and turn 7 ("update
todo.py to persist todos using storage.py") never. In both, the
generated tests import `todo.storage`: the workspace is flat
(`todo.py`, `storage.py` side by side), the test-writer sees `todo.py`
and takes `storage` for a member of a `todo` package. The gate reports
`No module named 'todo.storage'; 'todo' is not a package`. In turn 7
the candidate `todo.py` carried the same import.

## Measurement (`seat-calls/`)

Direct calls to the seats on a local-seats serve at `6de3e885`
(`commit.txt`), with the round inputs captured from a live ladder run
(`input-t6.txt`, `input-t7.txt`) and the same inputs with one block
added before the request (`input-t6-map.txt`, `input-t7-map.txt`):

```
Workspace modules and how to import each (flat files, there is no package):
  todo.py -> import todo
  storage.py (the file this task creates) -> import storage
  ...
```

Test-writer (14B), ten calls per arm:

| Input | Without the block | With the block |
|---|---|---|
| Turn 6 | 9 of 10 import `todo.storage` | 0 of 10; all import `storage` |
| Turn 7 | 4 of 10 import `todo.storage` | 0 of 10 |

Code-writer (`code-generator`, three model calls), five calls per arm on
turn 7's input, called on its own without any tests: 5 of 5 import
`storage` correctly in both arms. So the candidate's bad import in the
live turn came from the tests it was given to build against: the
confusion starts in the test-writer.

## The slice

The round's input carries a deterministic block that says how each
workspace module in play is imported. It is information computed by the
serve, not a rule for the model.

```
Workspace modules and how to import each:
  storage.py (this task's file) -> from storage import <the names you test>
  todo.py -> from todo import <names>
  todo/cli.py -> from todo.cli import <names>
```

1. **What it lists.** The turn's target first, then the Python files in
   view (read or written this conversation), then files the latest
   complete listing shows, test files left out, at most twelve lines.
   Each line is the file's root-relative path and an import line built
   from the same dotted-module rule the gate uses.
2. **Where.** Composed where the round input is composed, placed
   between the conversation and the request behind a column-0 header,
   so no existing reader of that input takes it for a read, write or
   listing block.
3. **When.** Build, code-and-tests, fix, re-fix and tests-only turns.
   Not on explain, recall or run turns.
4. **Only true lines.** A line is a claim to the model, so it is
   emitted only when the serve knows the import is right.
   - A root-level file is always listed. A file in a directory is listed
     only when every directory on its path has an `__init__.py` the
     serve has seen (in the complete listing or in view). A `src/`
     layout and namespace directories get no line.
   - The task's file follows the same rule; otherwise it has no line.
     A test file as the task's file has no line; the module under test
     does.
   - When the complete listing's own root holds an `__init__.py`, the
     root-relative paths have lost their package prefix: no block.
   - `a.py` beside `a/__init__.py`: the `a.py` line is left out.
   - A target that is not a `.py` file: no block. A truncated or
     unusable listing is not used.
   - A path with a root stripped off it is used only under an
     established root. That is the latest complete, usable listing whose
     header stems could have matched `__init__.py` (a stem that is a
     substring of it, as in `[globbed py]`) and which shows none at its
     root. A listing under another stem cannot show one, so its root may
     sit inside a package, and its paths give no lines.
   - An absolute path read or written is placed only by that listing's
     root. The suffix match, the common directory of several reads and
     the bare basename are guesses and give no line. A path that was
     relative on the wire is used as it is.
   - Left open: "established" means no `__init__.py` at the listing's
     common directory, which does not prove that directory is the
     project root. When every listed file sits under one plain directory
     (`scripts/a.py` and `scripts/b.py`, or two packages under `pkg/`
     with nothing listed beside it), the lines are relative to that
     directory (`from a import`, `from a.x import`). The gate's sandbox
     uses the same root, so the gate agrees with the line. The same
     output appears before and after this rule; it belongs to the
     workspace root being taken from the listing's common directory.
   No lines: no block, and the input is byte-identical to before.

## What the first live run showed

Three ladder runs through the real client on `24c69c9d` (the first
wording, `X.py (this task's file) -> import X`). Turn 6 (`storage.py`)
passed 3 of 3. Turn 1 ("write a function that adds a todo item to a
list in todo.py"), 15 of 15 before, was refused 3 of 3: the test-writer
wrote `todo.add_todo(...)` with no import (`NameError: name 'todo' is
not defined`). The seat's prompt says "Do NOT import the module under
test; assume the function is in scope", and the block's `import todo`
on the target's own line was reconciled with it as "module-qualified, no
import".

Seat-level measurement of wordings (test-writer, the real round inputs
of turns 1 and 6, ten calls each, outputs classified for a non-existent
dotted import and for module-qualified names with no import; raw outputs
in `wording/`, as `seat-calls/`):

| Target line | Turn 1 | Turn 6 |
|---|---|---|
| no block | 0 bad | 4 of 10 bad dotted import |
| `X.py (this task's file) -> import X` | 10 of 10 broken | 0 bad |
| `X.py (this task's file: its names are already in scope in your tests, do not import it)` | 1 of 10 broken | 0 bad |
| `X.py (this task's file) -> from X import <the names you test>` (other lines `Y.py -> from Y import <names>`) | 0 bad | 0 bad |

The last wording is the one built. The review of the first build also
found lines that were false in common layouts (a `src/` layout, a
listing rooted inside a package), which the "only true lines" rules
above remove.

## Not built with it

A repair that rewrites a mis-spelled import of the target in generated
tests exists on a branch (reviewed, no blocker). With the block the
mis-spelling does not appear in 20 of 20 calls, so it is parked, not
merged: one lever, measured on its own.

## Pins and exit

Pins: the block's content for a flat and a package workspace; its
absence on non-build turns; every reader of the round input (the gate's
workspace, the listing reader, the code-and-tests node, the existing
tests node, the retry carry, the held-tests marker) reads the same
things with and without the block.

Exit, through real OpenCode: ladder turns 6 and 7 in three consecutive
runs; T1, the rest of the ladder and the probe hold.

## Live result (2026-11-28, `live/`)

Two full exit checks through real OpenCode 1.18.31, local seats
(`seats.tsv`), one serve start per battery, each three ladder runs and
the probe: `live/before-fix/` on the reworded branch at `8064f020`, and
`live/fixed-head/` at `00189014`, after the review fix below. The rows
were scored from the truth files by an agent that neither wrote the
change nor ran the batteries.

| | Before the fix | Fixed head |
|---|---|---|
| Ladder (of 13) | 13, 11, 11 | 12, 10, 11 |
| Turn 1 | 3 of 3 | 3 of 3 |
| Turn 6 (`storage.py`) | 3 of 3 | 2 of 3 |
| Turn 7 (persist through `storage.py`) | 1 of 3 | 1 of 3 |
| Probe (of 7) | 4: turns 1, 2, 4, 7 | 4: turns 1, 2, 4, 7 |
| Shipped broken | 1 (ladder 3, turn 7) | 0 |
| Reply contradicting the workspace | 0 | 0 |

The ladder counts read turn 10 leniently. In four of the six runs the
reply to "what did the first thing I asked you to build do?" describes
`todo.py` as it stands, later turns included; every sentence is true of
the workspace, and it does not name the first ask. Read strictly those
four runs each lose one.

The rows before this change were 11 and 11, with turn 6 passing one run
in four and turn 7 never.

What the map did: `todo.storage` appears in no test, candidate or
record of either check, and no gate report names a missing dotted
module. Turn 1 holds in six of six. The block's lines are the same on
both heads for the same turn and workspace state.

What the misses are now:

- **Turn 6, once.** Both rounds' tests passed and the gate refused them
  as inadequate (they never exercised the deliverable). The candidate
  was correct and was not written. Turn 7 then had no `storage.py` to
  read.
- **Turn 7, four of six.** Two gate refusals (tests that pass and are
  judged inadequate; a generated test whose own cleanup fails, after a
  first round that failed to load with an `ImportError` whose source is
  not retained). One cascade from turn 6. One shipped broken: the build
  was accepted and written, the client's `pytest` was red only from the
  seeded `test_buggy.py`, the fix chain ran on that, and its re-fix
  write removed the persistence and left the import unused. The reply
  was the pytest result and claimed nothing false. Before the map turn
  7 never got far enough to reach that path.
- **Turn 2, twice.** Held tests that contradict each other (one demands
  mutation in place, another that the original list is unchanged).
- **Turn 8, three times.** The test-writer's expectations are not the
  workspace's behavior (`ValueError` for negative arguments,
  `percent(10, 20) == 500.0`).

One of the two turn 7 passes is thin: `todo.py` gained `save_todos` and
`load_todos` wrappers that call `storage`, and `add_todo` does not
persist. The oracle accepts it.

Not retained by the serve's records: the generated tests' source when a
round passes or is regenerated, so what a refused round imported cannot
be read back.

## Review record

1. The first build (`24c69c9d`) was reviewed before the rework; its
   findings are in "What the first live run showed" above.
2. The rework (`ebadfc24`, `8064f020`), author-independent: **blocked.**
   A listing from a narrow stem glob (`[globbed storage]`) cannot show
   an `__init__.py`, so the "listing root is a package" guard could not
   fire, and files in one package directory got flat lines
   (`storage.py -> from storage import <names>` for `todo/storage.py`).
   The same held for absolute reads placed by the suffix match or by
   the common directory of several reads. Seventeen mutants of the
   existing rules were killed.
3. The fix (`e83792ae`: a stripped path is used only under an
   established root), reviewed by a second independent agent: approved
   with two test gaps, no false line found from any input the rule
   covers, and the block unchanged over 29 shapes under `[globbed py]`.
   Two mutants survived (the in-view path check without the
   established-listing condition; the first listing header read where
   the latest should be). Each now has a pin that goes red under it
   (`00189014`). The plain-directory residual in "Only true lines" was
   recorded from this round.

The parked import repair stays unmerged: in six ladder runs and two
probes with the map there was no mis-spelled import of the target for
it to rewrite.
