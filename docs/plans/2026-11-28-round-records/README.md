# Round records (#183)

## The gap
A request's record (`artifacts/serving/<timestamp>/execution.json`) kept only
the last loop iteration's envelope. A round's tests, its executor report and
its verdict were there only when the tests were held for the next round.
Two captures on 2026-11-28 show it:
- A build refused "tests inadequate" after two rounds: nobody could read the
  tests to see why.
- A build accepted with tests that never exercised the new code: the tests
  were not in the record either.
A recorded turn could not be replayed against another gate rule either.

## The invariant
For every gated round a loop runs (accepted or refused, fresh or held), the
record keeps the node results verbatim: the test-writer's raw text, the
gather output, the executor's echo (the tests it ran after repair, the code,
the report, `tests_pass`, `participates`), the judge, and the accept gate
(`accept`, `tests_adequate`, the reason).

## Home: the engine's loop (a)
`LoopAgentRunner` hands each iteration's node results to a `LoopRecorder`
(`core/execution/loop_records.py`). The root executor adds the list to the
saved record as `loop_iterations`, one entry per iteration, with the loop's
path (`["seat", "round"]`) and iteration number. Child executors share the
root's list. Each root run starts from a fresh recorder, so a run that raised,
was cancelled or never saved leaves nothing in the next record. Two
overlapping runs on one executor instance still share it, as they share the
node sink; production builds a new root per run (the serve, the service), so
no per-run isolation is built for overlapping calls. The loop's response, its carry and the run's returned result are
not touched, and no script changes. Any ensemble's loop becomes inspectable.
A child ensemble's result inside an iteration is kept as its own node results
(a response is taken for one only when it has a child result's keys and its
entries each carry a `status`; any other text is kept raw).

Entries are appended as iterations complete: an inner loop's entries come
before the outer iteration that contains them, and parallel branches
interleave. A reader orders by `loop` path and `iteration`, not by list
position.

## Constraints and pins
1. Nothing reaches the client: `test_the_wire_and_the_loops_response_are_
   identical_with_the_record_off` (endpoint, build turn, record on vs off).
2. Nothing feeds a decision: the same test compares the loop's response
   (the source of the carry); `test_recording_changes_neither_the_response_nor_
   the_carry` pins the response and the next round's input;
   `test_the_returned_result_is_the_record_without_the_loop_iterations`.
3. Paths: the recorder adds none of its own, and scrubs none. Each
   node's response text is kept verbatim (the model-written code and
   tests, and script nodes' echoes of request content), and so is a
   failed node's error text, which is the script's own `error` field or
   an exception's message and can name any path they name. For the last
   iteration's terminal failure that text was already in the record;
   for earlier iterations and non-terminal nodes it is new. The gate
   runner's existing scrubbing of its reports applies; `test_a_round_
   whose_code_raises_with_a_sandbox_path_records_no_path` drives a
   raising round through it.
4. Bounded: 20,000 characters per text (response or error), 120,000 per
   iteration. The caps bound the kept text; cut markers are extra. A cut
   keeps a `...[truncated: N of M chars omitted]` suffix and a `truncated`
   field on the node. A response that is not text is kept as its JSON text
   under the same caps. Pinned in `test_loop_records.py`.
5. Recording never fails or changes a run: an error in recording is logged
   and swallowed in the loop runner.
6. Who sees it: the saved `execution.json` only. The artifact routes
   (`read_artifact` over REST and MCP) return the whole file, so an operator
   sees `loop_iterations` there. The serve's client never does.

## Shapes
Build (fresh and held code-only rounds) and tests-only are loops and are
recorded. re-fix has no loop, so its node results were already in the record.

## Not kept
The run's input, run metadata and usage, text past the caps, and any run that
saves no record (child runs share the root's record).

## Review record
An independent review approved the change with six findings, fixed in the
follow-up commit:
1. A failed node's `error` text was dropped; it is now kept, under the same
   caps and marked when cut.
2. A recording error could fail the loop; it is now swallowed and logged.
3. A recorder belonged to the executor, so an earlier run's entries could
   leak into the next record; each root run now starts a fresh one.
4. A dict or list response was kept whole and by reference, and markers could
   push an iteration past its cap; such responses are kept as JSON text under
   the caps, and the docs say the cap bounds kept text.
5. Model-written JSON with an `ensemble` key and a `results` dict was taken
   for a child run; a child's shape is now required.
6. The docs did not state entry order, what text is added, or that the
   artifact routes return the key.

A confirmation round on that commit found two requirements with no pin
(error text counting against the iteration budget; the per-node `status`
in the child-run shape) and the path sentence above overstated. Both
pins and the sentence are in the commit after it.

## Live (2026-11-28)

Two short checks through real OpenCode 1.18.31 on local seats, two
single-build turns each, on `ee8a03a1` and on `2e5694a4`: four of four
correct, and each build request's `execution.json` has one
`loop_iterations` entry for `["seat", "round"]`, 8 to 11 KB, holding the
test-writer's text, the code-writer's coder, critic and synthesizer
steps, the gather echo, the executor's report, the adequacy verdict and
the gate's. A request that did not build (the glob round) has no
`loop_iterations` key. Run directories:
`/Users/Shared/llm-orc-runs/2026-11-28-round-records-live` and
`-live-2`.
