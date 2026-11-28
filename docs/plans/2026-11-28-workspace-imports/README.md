# A build's sandbox holds the workspace modules its target imports (2026-11-28, #182)

## The miss

Probe turns 3 and 6 (2026-11-28,
`docs/plans/2026-11-28-code-and-tests-one-turn/live/`): the ask edits
`todo/cli.py`. The serve reads `todo/cli.py`, builds, and the gate
rejects in both rounds with `code failed to load: ModuleNotFoundError:
No module named 'todo.storage'`. `todo/cli.py` starts with
`from todo.storage import TodoStore`. The gate's sandbox holds the files
the conversation has seen (read or written), and nobody read
`todo/storage.py`, so the candidate cannot be imported there. No code
the build could write would pass.

The same ask against `todo/storage.py` works (probe turns 1 and 2): that
file imports nothing from the workspace.

## The slice

Before a build whose target file exists, the serve reads the workspace
modules that file imports, so the sandbox can load the candidate.

Deterministic, in `classify`, on the pass after the target's own read is
in view:

1. **What the target imports.** Parse the target's content from its
   read block with `ast`. Collect the modules of its top-level `import`
   and `from ... import` statements, relative imports resolved against
   the target's package.
2. **Which of those are workspace files.** Only a complete workspace
   listing decides: `a.b` is `a/b.py` or `a/b/__init__.py` under the
   listing's root when the listing shows it. A module the listing does
   not show is not the workspace's (standard library, installed
   package): left alone. For `from a import b`, `a/b.py` is a candidate
   too when `a` is a package in the listing.
3. **Read what is not in view.** Those files are requested in one batch,
   as the build's read step already does for several files. A package's
   `__init__.py` on the path to a module is read with it when the
   listing shows one, so the sandbox package is the real one.
4. **One level, bounded.** Only the target's own imports, not theirs. At
   most a fixed number of files (start at 8), within the existing read
   budget. If the target's workspace imports do not fit, the build goes
   ahead with what fits, as today: this slice makes more builds
   loadable, it does not add a refusal.
5. **No listing, or a truncated one:** no import reads; the build goes
   ahead as today.

A companion turn (code and tests in one turn) takes the same step: its
target is the source file.

## What it does not cover

- Imports of the imported modules (a second level), and imports the
  build ADDS that the target did not have. The gate's report names a
  missing module; reading it on that signal needs a client round trip
  from inside the round, which the turn's shape does not have today.
- A target that does not exist yet (a new module in an existing
  package).
- Dynamic imports, imports inside functions, `importlib`.

## Pins

Through the real serving chain with scripted seats, as the companion
chain fixture does:

1. Probe turn 3's shape: target `todo/cli.py` importing `todo.storage`,
   a complete listing showing `todo/storage.py`: the serve requests
   `todo/storage.py` beside or after `todo/cli.py`, and the build's
   sandbox loads the candidate (a scripted candidate that imports
   `todo.storage` passes the gate, where today it fails to load).
2. A target with no workspace imports: no extra read, the turn's passes
   are what they are today.
3. An import the listing does not show (`json`, `argparse`, a
   third-party name): no read requested.
4. A relative import (`from .storage import TodoStore`) resolves to the
   same file.
5. `from todo import storage` reads `todo/storage.py`; a package
   `__init__.py` shown by the listing is read with it.
6. Truncated or missing listing: no import reads, the build proceeds.
7. More workspace imports than the bound: the first N by the order they
   appear in the file are read, the build proceeds.
8. A module already in view (read or written earlier, latest
   observation) is not read again.

Exit: probe turn 3 converts to correct workspace truth through real
OpenCode (both files, existing behavior kept); turns 1, 2, 7, T1 and the
ladder hold.
