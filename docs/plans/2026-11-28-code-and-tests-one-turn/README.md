# Code and tests in one turn (2026-11-28, #182 slice C, #123)

## The miss

"In todo/storage.py, add a remove(todo_id) method ... Add tests for it
in tests/test_storage.py." is refused (probe turns 1 and 3, 2026-09-11
and 2026-11-27). `classify._TESTS_PRIMARY_RE` matches "add tests"
anywhere in the ask, so the turn routes to the tests seat alone: the
code half is dropped, tests are written for a method that does not
exist, the gate rejects them. The destination is also lost: the turn's
`file` becomes `test_storage.py`, not the `tests/test_storage.py` the
ask names.

The code-only version of the same ask works. It routes to the gated
build, which already writes tests first, builds against them, runs them
and accepts. Then the envelope ships the code and throws the tests away.

## The slice

An ask with a build clause and a tests clause that names a test file is
a build with a tests companion. The gated build runs as it does today.
On accept, the round's own tests, the bytes that ran against the
candidate, ship as a second file at the destination the ask names. Both
writes go out in one assistant message, code first.

Deterministic throughout; the only model calls are the round's existing
two.

1. **Routing.** A pure predicate: the text before the first tests
   match holds a build verb, and the ask names a `test_*.py` path. The
   turn then routes to the code seat with `tests_file` set to the named
   path, directory kept. Asks that say "with tests" and name no test
   file route as today.
2. **Seeing the test file.** The build's discovery listing says whether
   the named test file exists. If it does, it is read in the same batch
   as the source file. No tests write goes out unless a complete listing
   shows the file absent or an untruncated read of it is in view.
3. **The companion** (a script node in `build-gated-round`, after the
   executor). It makes the accepted tests standalone: a
   `from <dotted target> import <names the candidate defines>` line for
   names the shared namespace supplied, and a refusal for any other
   unbound name. For an existing test file it merges: imports not
   already present go after the existing header, the new `test_*`
   functions are appended byte for byte, and a name that collides with
   an existing test refuses. For a new file the standalone tests are the
   file.
4. **Carrying N files.** The envelope gains a second artifact; `shape`
   emits `deliverables`; `form_gate` checks each (any invalid entry
   refuses the turn); `emit` returns `writes` and no `file`/`content`,
   so a caller that does not know the key refuses instead of shipping
   the code alone. The caller emits one write call per file in one
   message. History renders every confirmed write of a message, and the
   recall ledger carries every path.
5. **Failing closed.** Any companion refusal refuses the whole turn with
   the reason. Each write is acknowledged from its own result, which is
   already the case since `2db7e4f6`.

## What it does not cover

- The workspace's own tests are not run, and real pytest collection in
  the workspace (its `pythonpath`, its conftest) is not checked: the
  gate's runner calls each test with no arguments in a flat sandbox. The
  next slice is a delegated `pytest` run after the writes, on the fix
  chain's write, run, verdict machinery.
- "With tests" asks that name no test file, and asks that name several
  source files.

## Before it: structure only

- `_is_tests_primary(task, named_basename)` and
  `_deliverable_file(...)` extracted from `classify.main`.
- `SignalBundle.tests_companion`, default false.

## Spike: several writes in one message (`two-writes-spike/`)

A stub chat-completions server (`stub.py`) answered one ask with three
`write` calls in one assistant message; real OpenCode 1.18.31 was the
client (`turn-1.jsonl`).

- All three were applied, including one in a directory that did not
  exist, and the next request carried three tool results, each under its
  own call id, each `Wrote file successfully.`.
- One of the three targeted an existing file the client had never read.
  OpenCode overwrote it without complaint. So the read in point 2 is the
  serve's own protection against clobbering a test file; the client
  will not provide it.

## Pins

Through the real serving chain with scripted seats (a fixture that
installs the gated build with echo test-writer and code-writer does not
exist yet and is part of this work):

1. Probe turn 1's ask, existing test file read: two writes in one
   message, the source file and the whole test file with its existing
   tests kept and the new ones appended.
2. Probe turn 3's ask, test file absent from a complete listing: two
   writes, the new test file standalone.
3. The named test file exists and was not read, or its read is
   truncated: no tests write.
4. A new test name collides with an existing one: the turn is refused.
5. The accepted tests use a name nothing binds: the turn is refused.
6. One write confirmed and the other refused by the client: each is
   stated on its own, and later history and the ledger hold only the
   confirmed one.
7. A code-only ask and a tests-only ask route and ship exactly as today.

Exit: probe turns 1 and 3 convert to correct workspace truth through
real OpenCode; turn 7, T1 and the ladder hold.
