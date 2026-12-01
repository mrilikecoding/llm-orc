# A failed seat still ends the round in an envelope

## The defect

When a round's first model seat failed (a seat error or a timeout), every
node after it was skipped, `dispatch` failed with "produced no successful
terminal agent", `unwrap` was skipped, and the loop ended with no envelope.
The turn got no refusal the serve composed and no retry input. It showed in
three places: the test-writer of `build-gated-round`, the code-writer of
`build-code-round` (the held round), and the code-writer of
`build-code-first-round` (patched earlier with an anchor on `candidate`).

## The structure

Each of the three rounds has an `anchor` node: `round_anchor.py`, no
dependencies, prints an empty line, always succeeds. `gather` depends on it
as well as on the seats. A failed seat now skips only the nodes that need its
output; `gather` runs on whatever exists, the executor refuses, and the
envelope composes `accept: false` and a retry input.

In the code-first round the anchor moved from `candidate` to `gather`. A
failed code-writer skips `candidate` and the test-writer, so no test-writer
call is spent on an empty candidate. The executor reads only `gather`, so
the anchor's output is never taken for a contract.

## What a failing seat yields

Refusal text is `Another round needed: <accept_reason>` (emit).

| Round, failing seat | accept_reason | Round 2 |
|---|---|---|
| gated, test-writer | tests did not pass; tests inadequate to verify the requirement | fresh gated round, retry input has no held tests |
| gated, code-writer | tests did not pass | held round: round 1's tests are carried |
| code-first, code-writer | the deliverable for todo.py no longer defines add_todo; an edit must ship the whole updated file | fresh, code-first again |
| code-first, test-writer | tests did not pass; tests inadequate to verify the requirement | fresh, code-first again |
| held, code-writer | the deliverable for todo.py no longer defines add_todo; an edit must ship the whole updated file | held again: the workspace's own tests are still carried |

A seat that fails in both rounds leaves the last envelope with accept false
and the refusal above. A held round that is round 2 ends the same way.

Against the released rounds: the gated code-writer case is unchanged (it
already ended in an envelope). The code-first code-writer case has the same
`accept_reason`; the executor report in the retry input now says no tests
were found, where it said the tests failed to load, since the test-writer is
not called. Rounds where every seat succeeds produce identical envelopes,
gather and gate outputs (run on both trees).

Pinned in `tests/unit/serving/test_failed_seat_envelope.py` through the real
`build-gated` loop with scripted seats.

## Recorded bound

The engine does not count a node that ran under `on_dependency_failure: run`
as succeeded for the nodes after it. A node is skipped when none of its
dependencies succeeded, so running `gather` under that setting would only
move the skip one node down. That is why the anchor is a real node with no
dependencies instead of a setting on `gather`.
