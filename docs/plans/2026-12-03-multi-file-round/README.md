# A round that delivers several files

Status: design, not built. Slice 0 (a replay) is done. The option below
is a recommendation waiting on the practitioner. Groundwork: a read of the code and of the edit
battery's records (2026-12-03), no model calls.

## The failure

The edit battery (`benchmarks/agentic_serving/edit_battery/`, three runs
in `/Users/Shared/llm-orc-runs/2026-12-03-edit-battery/`) passes every
single-file Python edit, 21 of 21, and refuses every ask that needs more
than one file, 3 of 3 each:

- ask i: a method in `todo/storage.py` and a command in `todo/cli.py`;
- ask j: priority across the store, the CLI and the tests (probe ask 6);
- ask o: a rename and its callers, the tests included (shipped wrong in
  two runs: only the source file was renamed, the suite went red).

## What the records show

For asks i and j the code-writer already did the work. In 11 of 12
refused rounds it wrote one fenced block per file, each labelled with
its path, and for ask i both blocks were correct. The serve then lost
them:

- `_helpers.extract_code` joins every code block with a newline, so two
  files become one that does not parse (`SyntaxError at line 50`: the
  second file's `from __future__` import).
- The gate's sandbox holds the workspace at real paths and overlays the
  candidate on ONE target path, so even a parsed candidate would run
  against the old second file.
- The envelope and the shape carry one code artifact, plus at most one
  tests file whose path comes from the ask.

So for a change across named files the gap is the serve's plumbing, not
the seat. The side nearest the client is already built for several
files: `emit` writes a list, the caller sends several writes in one
message, each write is confirmed by its own result, and the form gate
refuses two entries for one path.

Ask o is different. The serve read only the source file, the round's
one test called the new name and passed, and the existing test that
still called the old name was never in view.

## Recommendation: one round, several files, split by label

Keep one code-writer call and one gate. Add a deterministic splitter and
a path map.

- **Which files.** The set is decided before the round, by code: the
  source files the ask names (the reading the serve already has, which
  already reads them all). The seat never adds a path.
- **The splitter.** Each code block of the seat's reply is attributed to
  one path of that set by its label. An unknown label, two blocks for
  one path, a block that does not parse, or a path of the set with no
  block and no "unchanged" statement: the round is refused with a
  closed reason. A reply with one unlabelled block on a one-file turn is
  today's case and takes today's path.
- **The gate.** The sandbox overlays the whole map on the workspace and
  runs the round's tests against it. The rule that the tests must fail
  on the files as they were runs against the set as it was. All files
  are accepted or none.
- **The envelope.** A list of path-tagged artifacts, destinations from
  the decision, never from the seat.
- **Delivery.** The existing several-writes message. Nothing lands
  unless the whole set was accepted. If the client itself fails one
  write, the others have landed and the reply says so write by write,
  as it does today; no design can undo a client's write.
- **The single-file turn is not touched.** The new route applies only
  when the set has two or more files, and any prompt change for it is a
  variant used only there, so the 21 of 21 is not at risk.

Options set aside: a plan seat then one code-writer per file (about
300 s a round for three files, against a 660 s loop bound, and the seat
is already producing per-file blocks without it); sequential single-file
rounds (each round's tests would test the whole ask and refuse, and a
rename is red between its steps).

## Write effects are not needed for this

The roadmap's next engine step was write effects (`client: write`,
keyed by path) with the fix chain as a shape, and multi-file delivery
looked like its first use. It is not: the existing write message
already carries several files. `client: write` would also need writes
inside loops (refused today) and a memo that hits behind `dispatch:`
(it misses on every run today), or each re-entry would re-run the build
seat. So this work and the engine line stay separate, and this one is
the smaller.

## Slices

0. **Replay first, no model calls.** A splitter and a path-map overlay
   in a spike, run on the recorded rounds of asks i and j (the seat's
   replies and the round's tests are in the records). It answers whether
   the recorded candidates would have been accepted, and whether the
   gate's runner (one shared namespace today) behaves with several
   files. If the recorded replies do not pass, the plumbing is not the
   whole story and this note is revised before anything is built.
1. **Ask i: two or more named source files.** The route, the splitter,
   the map in gather and the executor, the envelope as a list. Battery
   after: ask i converts, the seven passing kinds hold.
2. **Ask o: the callers a rename breaks.** The target's own test file
   joins the set when the candidate breaks it (this builds on the
   existing-tests check that makes ask o an honest refusal first), then
   reverse importers, which need a complete listing.
3. **Ask j: no file named.** A seat proposes the files as a closed form,
   each path required to be in the complete listing and read in full,
   the pattern `command_resolve.py` uses for ruff targets.

## Slice 0 result (2026-12-04, no model calls)

Twelve recorded rounds of asks i and j, split by label and replayed
through the real gate code with the files overlaid
(`/Users/Shared/llm-orc-runs/2026-12-04-multi-file-replay/RESULTS.md`,
spike on `spike/multi-file-replay`).

- **Ask i converts on plumbing alone.** All six split replies pass the
  battery's hidden oracle. The gate accepts 4 of 6, all three first
  draws, with no wrong accept; the two refusals are faults of the
  recorded tests. Label forms seen in 29 blocks: a heading with the
  path or the bare file name in backticks (17), a first-line `# path`
  comment (7), a bold line (2), none (3, one reply).
- **Ask j does not.** The replies are mostly fragments, the record has
  no usable file set, and a whole test file the model wrote dropped the
  three seed tests. It needs slices 2 and 3.
- **The judge matters, and today's is fragile.** The gate's runner
  executes the candidate and the tests in one namespace, so names the
  solution file imports leak into the tests:

  | judge, on ask i's six rounds | accepted, all correct | refused, all correct |
  |---|---|---|
  | today's runner, `storage.py` as the solution file | 4 | 2 |
  | today's runner, `cli.py` as the solution file | 2 | 4 |
  | the whole-file run under real pytest | 1 | 5 |

  Three rounds pass only through a leaked `Path` or `json`; under real
  pytest they fail with a NameError in the tests, though the code is
  right. The serve's existing import repair did not change that in the
  replay.
- **Found on the way, in the serve as it is:** generated tests can write
  fixed paths under the machine's temp directory, because the gate runs
  its children with an empty environment and a private working
  directory but no private temp directory. One recorded round read as
  refused, and as accepted once the leftover file was removed.

**So slice 1 keeps today's judge**: the first file the ask names is the
solution file, as the single-file rule already has it, and the other
files of the set are overlaid. That converts ask i on the recordings
and changes nothing for single-file turns. Moving the gate to real
pytest is separate work: it needs the import repair to cover the names
the tests use, shown first on these recorded rounds, and it changes
the fail-on-prior rule (per-test children and one code string today).

## Not settled

- Whether ask i's recorded tests pass once both files are overlaid (one
  recorded test uses names it never imports). Slice 0 answers it.
- Whether a prompt variant that asks for labelled blocks changes the
  code-writer's accuracy. A seat-level rerun on the recorded inputs.
- How the real client orders several writes and what it does when one
  fails. Only success has been seen.
