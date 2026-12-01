# Code-first round for edits

## What routes where

`route_round.py` picks the round for each pass of the `build-gated` loop:

| Round input | Round |
|---|---|
| carries the HELD TESTS marker, or the `spec` node handed a held input | `build-code-round` (held, code only) |
| fresh, and gather would report `prior_status == "known"` | `build-code-first-round` |
| anything else (new file, unknown or unplaced prior, no target, any error while deciding) | `build-gated-round`, as before |

The router calls `accept_gather.round_prior_status(round_input)`, the same
target and prior-status code gather runs (`_target_path`, then the workspace
entries, then `_prior_status`). `test_the_choice_agrees_with_what_gather_reports`
pins that the router picks code-first if and only if the round is fresh and
gather reports `known`.

`build-code-first-round` runs the code-writer first on the round input alone,
then `candidate_code.py` hands the test-writer seat
(`test-writer-from-candidate`) the extracted code as plain text, then the
tests are written from the request plus the candidate. From `gather` on the
node graph equals `build-gated-round`'s (`test_the_tail_is_build_gated_round_node_for_node`),
so the gate's controls are unchanged: the tests must pass on the candidate and
fail on the file as it was. Neither file registers as a capability part
(no `topaz_skill`, no `serves`).

## The measurement

`docs/plans/2026-11-29-edit-shapes-spike/README.md` (spike branch
`spike/edit-shapes`): 30 rounds per arm on recorded edit inputs, local seats.

| arm | candidate correct | accepted and correct | accepted and wrong |
|---|---|---|---|
| tests first (released) | 17 | 2 | 0 |
| code first | 26 | 10 | 3 |

The same code-writer is right 26 of 30 when it goes first and 17 of 30 after
the test-writer. The project owner chose the code-first round for edit turns.

## Round 2 after a refused code-first round

The envelope is shared, so nothing new was needed. Both cases run through the
real loop with scripted seats:

- Tests adequate and participating (`test_a_refused_round_with_adequate_tests_is_held_in_round_two`):
  the envelope carries them under the HELD sentinel and round 2 is the held
  code-only round (nodes `code_writer`, `gather`, `executor`, `accept_gate`,
  `companion`, `envelope`). Here the tests were written from a candidate, so
  holding them means the tests stay and the code is regenerated against them.
- Otherwise (`test_tests_not_worth_holding_send_round_two_code_first_again`):
  no sentinel, round 2 is fresh, and it routes code-first again.

An existing-tests turn is held from round 1, so it never goes code-first
(`test_an_existing_tests_turn_is_held_and_never_code_first`). A companion turn
on an edit goes code-first and still ships its tests file
(`test_a_companion_edit_goes_code_first_and_still_ships_its_tests`).

## A failed code-writer

The code-writer is this round's first seat, so a seat error or timeout used to
skip every node after it and leave the loop without an envelope. The round
now has an `anchor` node (it always succeeds) as a second dependency of
`gather` (see `docs/plans/2026-11-30-failed-seat-envelope/README.md`). A
failed code-writer skips `candidate` and the test-writer, so no test-writer
call is spent, and the chain from `gather` on ends in a refusal envelope with
accept false. Its `accept_reason` equals `build-gated-round`'s on the same
input and the same failing seat; the executor report in `retry_input` says no
tests were found. Round 2 is a fresh code-first round that can accept.

## Recorded bounds

- Three rounds in the measurement were accepted and wrong, all on the
  complete-todo ask, which leaves the representation open: two candidates
  removed the item instead of marking it and their tests asserted the removal,
  and one shipped a usage example that runs on import.
- The seat prompt is kept as measured: the released test-writer text plus one
  paragraph. Its opening line still says "You write tests FIRST, before the
  implementation exists", which no longer describes the order. Changing it
  would change the text the numbers belong to. The prompt also keeps the
  released text's em dashes.
- The loop record's iteration for a code-first round has a `candidate` node
  whose response is plain code, not JSON. A reader that parses every node
  response as JSON must skip it (the round-record endpoint test now does).
- No live row yet: nothing here was run against a serve or a model.
