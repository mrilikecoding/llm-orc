# A write counts only when the client confirms it (2026-11-27, #155)

## The defect

Through Pi as the client, the serve emitted a `write`, the client
refused it (an argument validation error; nothing reached disk), and the
serve replied "Wrote todo.py.". Record:
`docs/plans/2026-11-27-pi-client-spike/` (run 2).

In `src/llm_orc/web/serving/serving_ensemble_caller.py`, "a write
happened" comes from the tool call the serve itself emitted
(`_wrote_path_this_turn` reads the assistant's own `tool_calls`), not
from the client's tool result:

- `_write_continuation_ack` returns `Wrote <path>.` and consults the
  result only on a fix-led turn.
- On that fix path, `_write_result_failed` is a negative list (starts
  with "error" or "file not found", contains "rejected permission", or
  is empty). "Validation failed for tool ..." is on none of them, so a
  refused write chains into a delegated run that can frame an unapplied
  fix as verified.
- Later turns read history rendered as `[wrote <path>]`.
- The recap post-check (#133, #134) verifies claims against a ledger of
  shipped writes; a false entry corrupts the check.

It is not specific to Pi. Any client whose write fails gets the same
claim. OpenCode's write did not fail in the recorded batteries.

## The invariant

A write counts as shipped only when the client's tool result positively
confirms it. An error, a refusal, an unrecognized result, an empty
result or a missing result is "not confirmed": the serve does not say,
record or build on that write. This is positive completeness (recognize
success, never enumerate failures); unknown shapes fall to the loud
side.

Recognized success, each with its evidence, held in one constant:

- OpenCode: `Wrote file successfully.` All 140 completed write results
  in the recorded runs (`docs/plans/**/turn-*.jsonl`).
- Pi 0.85.1: `Successfully wrote to <path>` (its write tool's source).

A client whose success text is not listed gets the honest "not
confirmed" answer. A form is added only with evidence beside it.

## What the fix must cover

Inventory every consumer that derives "a file was written" from an
emitted call or from history, in `src/llm_orc/web/serving/` and
`.llm-orc/scripts/agentic_serving/`, and make each read confirmed
writes: the ack, the fix chain, later-turn history, the session record
and recall ledger, any routing that asks whether a file exists, trace
fields. A write is matched to its own result by tool call id.

Pins, each red first, driven through the serve's real turn handling:

1. A build turn whose write result is the spike's validation error: no
   claim, an honest "not confirmed" naming the file, nothing downstream
   treats it as written.
2. The same for a permission refusal, an empty result, unrecognized
   prose, and no result at all.
3. Each recognized success form still yields `Wrote <path>.` exactly as
   today. Every recorded battery depends on this.
4. Fix-led: a refused write does not chain into the delegated run.
5. A later turn after an unconfirmed write: history does not render
   `[wrote <path>]` for it, and a recall question is not grounded on it.
6. Two writes in one turn, one confirmed and one not, each on its own.
7. A success line forged in user text, or in another tool's result,
   confirms nothing.

The unconfirmed reply is short and path-free beyond the file the user
named; at most a capped single-line excerpt of the client's result
(#175 is the rule for what a refusal may carry).

## Before merge

An author-independent review that hunts for a path still claiming or
building on an unconfirmed write, and for any change to OpenCode's
normal path. A live row through a real serve. `make test`, `make lint`
and `make wheel-check` on main at each merge step.
