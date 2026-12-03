# A memo for model nodes under replay

Status: the engine half is built on `feat/model-node-memo` and in its
review fix wave; the serving half is not built. The practitioner agreed
the first consumer and, after the review, the turn nonce as the scope
(2026-12-02).

## The problem

A turn with a client effect is several requests, and every request runs
the shape again from the top. A script node repeats itself; a sampled
model node does not. So a model node upstream of a client effect gives a
different answer on each request of one turn, and takes its full time
each time (a build seat is minutes). Evidence: `spike/engine-2`
(`docs/plans/2026-11-30-engine-spike-2/README.md` on that branch, stubs
and a fake client): model-node runs went from 5 and 3 to 1 each with a
memo.

## The key

`sha256(scope, node path, input digest, config digest)`.

- **Scope** is an opaque string the caller gives the engine. The engine
  never invents one, and with no scope there is no memo.
- **Node path** as the engine already reports it (fan-out instance,
  child ensemble and loop iteration included).
- **Input digest**: the exact text the model node is given, which
  already holds each dependency as its response, or its status and
  reason when it did not succeed.
- **Config digest**: the node's config with its profile folded in the
  way the model factory folds it, the fallback profile's contents
  included, so a changed prompt, seat or option never answers from an
  old entry. Fields that only route, guard or bound the node are left
  out by name; a field added later is in the digest by default.

A caller that wants several samples of one node (the search loop's
planner pool) puts a sample index in the scope.

## The serve's scope: a nonce for the turn

The first design used the turn salt that effect ids use (the boundary
user message's text and its ordinal). Review showed that is wrong for a
store on disk: the salt is the same for any conversation that asks the
same thing at the same position, so a new session would replay an old
sample for up to a day, including the session a user starts because the
first answer was bad. The serve's session id does not fix it: with no
`user` field from the client it is a digest of the first user message,
so two sessions that open with the same ask share it.

So the serve mints the scope:

- On a request whose turn has no effect call ids in its history, the
  serve draws a random nonce. It is the memo scope, and it is embedded
  in the id of every effect call the turn issues.
- On a later request of the turn the serve reads the nonce back from
  those ids. Same nonce, same scope, so the model nodes hit.
- A new session, a new turn, or a first request sent again has no such
  id and gets a new nonce and a fresh sample. A first request sent
  again therefore runs its model nodes once more; nothing the first run
  issued was answered, so nothing is inconsistent.
- This needs only what effects already need: a client that returns
  call ids as it got them (seen live with the real client). An id whose
  nonce does not match the turn's is handled as an unmatched answer is
  today.
- It changes the effect id format released in v0.30.0. Ids live only
  inside one turn, so nothing stored depends on the old format.

A turn that issues only the older, non-effect tool calls carries no
nonce, so a model node in such a flow is not memoized. That is today's
behavior.

## Rules

- Model nodes only in this slice. Script nodes re-run. A child ensemble
  is not stored whole; its model nodes are stored one by one.
- Only a successful result is stored, and not an empty one or the text
  of a missing content. Whether a length-limited partial can be told
  apart at this layer is being checked in the fix wave.
- Store if absent, then return what is stored. Runs that race end on
  one sample, and a run that lost the race still has its tokens
  counted.
- A hit spends no tokens, and is marked as a hit in the dispatcher
  event and in the node timing records, so a hit is never read as a
  fast model. The prompt-side usage of the original run stays with the
  entry so the serve's truncation check can still see it.
- An error while computing a key means no memo for that node on that
  run. The memo never makes a node fail.
- One file per key under the serve's state directory, written to a
  temporary name, synced and linked into place. Entries older than a
  day are removed when the serve starts.
- A lost entry must cost one re-run and nothing else. That holds only
  when the effect a model feeds is keyed by path, not by its arguments
  (ran on the spike). Today's effect id includes the arguments, so a
  re-sampled argument would end the turn with an unmatched answer. This
  slice's first consumer sends registry arguments, and the fix chain as
  a shape brings `key: path` for writes.

## What this is not

The cross-run cache the search loop needs (search responses that expire
after about a week, embeddings keyed by the exact model file, both
shared across threads; plans kept per thread) is reuse of pure or
slowly changing results. The memo is replay consistency inside one
scope and dies with it. They share a storage helper at most. The cache
needs the purity contract on #161 and is not in this slice.

## First consumer and the live check

`run-command`'s `select` becomes a model seat that fills the registry's
closed form (command and validated relative paths), checked by the
validator that exists. It is the smallest real flow with a model node
upstream of a client effect, and it fixes "no ruff target is honored".

- The seat must read input that is the same on every request of the
  turn. The serve's root input is not: its context, read paths and
  write count include what came after the user message. So the seat
  reads a script node's output (the ask alone) with
  `input_scope: dependencies`.
- Serving half: the nonce and the id format, the memo attached with a
  directory under the state dir, `prune` at startup, the seat, the
  190-ask parity set as the regression.
- The batteries hold no run ask that names a target, so the records
  give no occurrence rate for this seat. It is built as the memo's
  first consumer and live check, not for a conversion.
- Live: probe asks 4 and 5 and a ladder (copy
  `/Users/Shared/llm-orc-runs/2026-12-02-client-effect-final/run.sh`),
  plus a ruff ask that names a path. Assert a memo hit on the second
  request of that turn. Review after that run.

## As built: the targets seat (serving slice 2)

`run-command` is now `select` (script) -> `targets` (model, profile
`agentic-tier-cheap-summary`, `input_scope: dependencies`, `when:
${select.ask_targets}`) -> `resolve` (script) -> `run` -> `verdict`.
Nothing under `src/` changed.

- `select` still reads the ask once for the command and the refusals
  and adds `ask_targets` (true only for a ruff ask that is not refused)
  and `ask`. Pytest asks and refused asks never reach the seat; the
  190-ask parity test is unchanged.
- The seat's input is select's output, the same on every request of a
  turn, so request two replays it from the memo (a `memo_hit` row in
  `node-times.jsonl`).
- `resolve` uses a proposal only when it is `{"paths": [strings]}` and
  every path is a whole token of the ask and passes the registry's path
  rule. Else `ruff check .`, with `rejected` set to one of
  `seat_unavailable`, `not_closed_form`, `not_in_ask`, `not_a_path`
  (empty when the proposal was used or was an empty list).
- `verdict` is unchanged: a rejected proposal ran the whole project and
  the reply says so.
- Tests: `tests/unit/serving/test_serving_command_resolve.py` (script
  level, with the per-row oracle for the ruff rows) and
  `tests/unit/web/test_serving_run_targets_flow.py` (real caller, stub
  model).
- Abstaining: select does not ask the seat when the ask also reads as
  the pytest phrasing or holds an exclusion word (except, excluding,
  exclude, without, not, skip, ignore). Those asks run `ruff check .`.
  Matching compares the proposal and the ask's tokens after dropping a
  leading `./` and a trailing `/` on both sides.
- `resolve` has no `on_dependency_failure`: it runs without it when the
  seat is skipped or fails. `input_scope: dependencies` stays, with a
  flow test that the seat's input is select's block and the same on
  both requests.
- Measured with the real 1.7B seat through a local serve, on the
  oracle: the oracle's command was issued in 102 of 105 requests; the
  three misses ran the whole project; none ran a wrong target; no
  reply was code-fenced. Records:
  `/Users/Shared/llm-orc-runs/2026-12-02-targets-seat/`. This was taken
  before the abstaining rule and the two-sided normalization; with them
  two oracle rows changed to the whole project and one of the three
  misses (`src/` for `./src/`) would be accepted.
- Latency: a ruff ask's first request went from no model call to about
  6 s at the median, and up to the seat's 90 s timeout if the model
  hangs. The second request replays from the memo.
- Limit that stays: a loose word that is both a token and a valid path
  is accepted if the seat proposes it (`tests` for "run ruff on the
  tests"; that exact ask now abstains, others may not). The reply names
  the command that ran.

## Live check (2026-12-02, real client, local seats)

Run on the slice 2 branch (`02198a5e`), independently scored from
workspace truth; records and `score.md` in
`/Users/Shared/llm-orc-runs/2026-12-02-memo-live/`.

- The client returned all 6 serve-issued call ids unchanged at 39
  characters.
- Three memo hits, all on the targets seat on the second request of its
  turn (6.6 s, 2.0 s and 4.1 s on request one, 0.001 s on request two).
  No build or test-writer seat was answered from the memo.
- "Run ruff check on todo/ and report what it finds." ran
  `ruff check todo`; probe ask 5 ran `ruff check .`; both replies match
  the client's output.
- Ladder 12 of 13 (11 correct, turn 2 refused, turn 9's expected
  refusal), nothing shipped wrong; probe 4 of 7 (asks 1, 4, 5, 7). One
  ladder and one probe: ask 3 passes about one run in three and missed
  here.

## Open

- A turn that suspends on a client call leaves the child shape's node
  results out of `execution.json`, so a rejection reason of `resolve`
  cannot be read from the serve's records. The seat's raw replies were
  read from the memo entries for the measurement above.
- The memo with the real gated build seat (minutes a call) is still not
  measured; it comes with the fix chain as a shape.
- A model node downstream of a `dispatch:` node misses on every run:
  the dispatch result it reads carries timestamps and resource figures
  (ran in review). `ensemble:` and `loop:` results upstream are stable.
- `prune` runs only at startup, so a serve that stays up keeps every
  entry until it restarts. File reads and writes block the event loop
  for small files.
- A system prompt that changes on every request (a clock) would miss
  every time if a node reads it. No real client has been checked for
  this.
- Whether the real client sends message content as a list of parts
  (the turn salt reads only string content) is not checked.
