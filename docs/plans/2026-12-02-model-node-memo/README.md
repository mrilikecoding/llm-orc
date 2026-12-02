# A memo for model nodes under replay

Status: design, not built. The practitioner agreed the key scope and the
first consumer on 2026-12-02.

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
  never invents one, and with no scope there is no memo. The serve
  passes the turn salt it already computes for effect ids
  (`client_effects.turn_salt`: the boundary user message's text and its
  ordinal among the user messages).
- **Node path** as the engine already reports it (loop iteration
  included).
- **Input digest**: the node's resolved input, each dependency reduced
  to status and response.
- **Config digest**: the node's prompt, model profile and options, so a
  changed prompt or seat never answers from an old entry.

Why the turn salt and not the spike's digest of every message up to the
boundary: main's effect ids already define a turn this way, and one
definition should serve both. It also gives the better half of each
option the spike named. A rewrite of earlier history does not miss,
unless it changes what this node reads, and then the input digest
misses. The same ask in a new turn has a new ordinal, so it gets a
fresh sample.

A caller that wants several samples of one node (the search loop's
planner pool) puts a sample index in the scope.

## Rules

- Model nodes only in this slice. Script nodes re-run. A child ensemble
  is not stored whole; its model nodes are stored one by one.
- Only a successful result is stored.
- Store if absent, then return what is stored. Two runs of one turn at
  once (a client that sends the request again) end on one sample.
- One file per key under the serve's state directory, written by temp
  file and rename. Entries older than a day are removed when the serve
  starts.
- A lost entry must cost one re-run and nothing else. That holds only
  when the effect a model feeds is keyed by path, not by its arguments
  (ran on the spike). Today's effect id includes the arguments, so a
  re-sampled argument would end the turn with an unmatched answer. This
  slice's first consumer sends registry arguments, and the fix chain as
  a shape brings `key: path` for writes.

## What this is not

The cross-run cache the search loop needs (search responses that expire
after about a week, embeddings keyed by the exact model file, both
shared across threads) is reuse of pure or slowly changing results. The
memo is replay consistency inside one scope and dies with it. They
share a storage helper at most. The cache needs the purity contract on
#161 and is not in this slice.

## First consumer and the live check

`run-command`'s `select` becomes a model seat that fills the registry's
closed form (command and validated relative paths), checked by the
validator that exists. It is the smallest real flow with a model node
upstream of a client effect, and it fixes "no ruff target is honored".

- Engine half: the memo at agent execution, tests with a sampled stub
  (runs per turn, a lost entry, a changed config, two runs at once).
- Serving half: the scope from the turn salt, the seat, the 190-ask
  parity set as the regression.
- Rates first: from the round records and the parity set, how many run
  asks name a target today's selection ignores.
- Live: probe asks 4 and 5 and a ladder (copy
  `/Users/Shared/llm-orc-runs/2026-12-02-client-effect-final/run.sh`),
  plus a ruff ask that names a path. Review after that run.

## Open

- The memo with the real gated build seat (minutes a call) is still not
  measured; it comes with the fix chain as a shape.
- A system prompt that changes on every request (a clock) would miss
  every time if a node reads it. No real client has been checked for
  this.
