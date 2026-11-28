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

1. **What it lists.** The turn's target first, then the Python files in
   view (read or written this conversation), then files the latest
   complete listing shows, test files left out, at most twelve lines.
   Each line is the file's root-relative path and its import line, from
   the same dotted-module rule the gate uses. The header says whether
   the listed files are flat or in packages only by what the paths show.
2. **Where.** Composed where the round input is composed, placed
   between the conversation and the request, in a form no existing
   reader of that input takes for a read, write or listing block.
3. **When.** Build, code-and-tests, fix and tests-only turns. Not on
   explain, recall or run turns.
4. **When it cannot be known.** A path that cannot be made
   root-relative (an absolute path with no workspace root) is left out.
   No lines: no block.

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
