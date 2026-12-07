# files-seat

**Status:** run. Written after the fact, as the worked example of a
card: this candidate was built and run on 2026-12-04 to 2026-12-05,
before cards existed.

**Idea and source.** Reduce an edit request to a set of files, generate
each file, and test the set before writing anything: problem reduction
with generate and test, with heuristic classification in the seats (a
model fills a closed form, code checks it). Candidate C in
`docs/plans/2026-12-04-architecture-candidates/README.md`, which holds
the literature: at small model sizes, staged pipelines with a verifier
beat a free tool loop, and tests written by the model that wrote the
code are a weak check.

**Shape.** One ensemble, re-run on each client request; a script picks
the step from what the conversation already holds.
1. `state` (code): list files, or move to the next step.
2. `locate` (model): which files to read, as a closed form.
3. `plan` (model): files to change, or "nothing to change" with a
   reason from a fixed list.
4. `plan_check` (code): validate the plan, build one prompt per file.
5. `edit0..5` (model): one call per file, returning the whole file.
6. `gate_test` (model): a test file for the request.
7. `verify1` (code): overlay the files, run every test in view.
8. `redo0..5`, `verify2`: one retry with the failing tests named.
9. `emit` (code): write all files in one message, or refuse.

**Serving project.** `spikes/arch_bench/files_seat/` on
`spike/arch-bench-files-seat` (`7332ba45`). Two variants beside it:
`files_seat_redraw` (the retry also redraws the generated test) and
`files_seat_8b` (the 8B in the edit seats).

**Client.** OpenCode.

**Models in seats.** Local. The 14B in every seat; the 8B in the edit
seats in one variant.

**Memory.** None beyond the client's conversation, which the ensemble
re-reads on each request.

**Engine primitives.** Used: script nodes, model nodes with guards,
client effects for list, read and write. Missing, and what was done
instead:
- A fan-out over a list whose length is known only at run time. The
  engine's fan-out would have copied the whole conversation into every
  prompt, so the edit seats are six fixed slots.
- A way for a script node to see or run the client's whole tree. The
  gate runs on the files that were read, so a test that imports an
  unread module cannot run.

**Prediction.** Set by the research pass before the run: 11 of 15 on
seed A would say stop investing in the current pipeline's shape.

**Run.** 2026-12-04 and 2026-12-05, through OpenCode. Records under
`/Users/Shared/llm-orc-runs/2026-12-04-arch-bench/`.

| | seed A, of 15 | seed B, of 8 |
|---|---|---|
| the serve on main (control) | 8, with 1 shipped wrong | 0, with 1 shipped wrong |
| files-seat, two runs | 12 and 13, none wrong | 0, none wrong |
| files-seat-redraw | 13, none wrong | not run |
| files-seat-8b | 14, none wrong | not run |

By kind on seed A: it passes what main has no route for (a fix naming
a failing test, a README edit, a config edit, "already there", changes
across two to four files, a rename with its tests). Its refusals were
correct edits rejected by a wrong generated test.

By kind on seed B, a 26-file package: every ask refused or timed out.
The whole-file seat does not return a 460-line module within its time
limit, and the gate cannot run tests that import files it has not
read.

**Verdict.** Promising on a small repository and blocked on a real
one. The prediction was met on seed A, and the smaller edit model did
as well as the larger, so the shape and not the model carries the
gain. Seed B shows the two primitives above are not optional: the
unit of output has to be smaller than a file, and the gate has to see
the tree. Both are engine questions to bring to the practitioner
before the next candidate works around them.
