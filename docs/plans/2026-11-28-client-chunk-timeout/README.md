# A turn over five minutes can never finish behind OpenCode (2026-11-28, #183)

## What the node times showed

Probe turn 6 (a priority feature across storage, CLI and tests) ended in
a client timeout at 780 s in both 2026-11-27 runs, with the client's last
event at 609 s. The first live run of `node-times.jsonl`
(`turn-6-node-times/`, the timing branch at `9b95f2dc`, test-writer on
the 14B seat) shows what that was:

| Attempt | Started | How the turn ended | Where the time went |
|---|---|---|---|
| 1 | 05:46:59Z | cancelled at 299.99 s | round 1: test-writer 30 s, code-writer 123 s (coder 69, critic 14, synthesizer 41); rejected; round 2: test-writer 25 s, coder 109 s, critic cancelled |
| 2 | 05:52:02Z | cancelled at 299.99 s | round 1: test-writer 37 s, coder 210 s, critic 14 s, synthesizer cancelled |
| 3 | 05:57:06Z | cancelled at 169 s (the battery's 780 s cap) | round 1: test-writer 28 s, coder cancelled at 141 s |

Nothing was stuck. Each attempt was a fresh build from the start, and
each was cancelled by the client at 300 s. The control turn in the same
run took 145 s: test-writer 25 s, code-writer 117 s.

## Why

OpenCode 1.18.31 aborts a request when no chunk arrives on the stream
for 300 s, and then sends it again. Its installed binary has
`chunkTimeout ?? 300000` and `headerTimeout ?? 300000`, described as
"Timeout in milliseconds between streamed SSE chunks ... If no chunk
arrives within this window, the request is aborted". The serve sends
nothing on the stream until the turn is finished. So a turn that needs
more than five minutes is aborted and restarted until the user gives up.

The batteries' 780 s cap was sized for "the seat's 720 s two-round
budget"; behind this client that budget cannot be spent. On
2026-09-11, behind OpenCode 1.17.15, the same turn ran 397 s and
finished.

## Spike: does a keep-alive hold the stream open (`keepalive-spike/`)

A stub chat-completions server (`stub.py`) stays silent for 330 s and
then answers. Real OpenCode 1.18.31 is the client. Three arms:

| Arm | What the stub sends while silent | Result (`requests-<arm>.jsonl`) |
|---|---|---|
| `none` | nothing | the client sent the request again at 303 s; the first connection was found gone at 340 s; the run hit its 420 s cap with no answer |
| `comment` | an SSE comment line (`: keepalive`) every 20 s | answered at 340 s, one request |
| `delta` | an empty-content delta chunk every 20 s | answered at 340 s, one request |

Either keep-alive stops the abort. The comment line carries no content
and is plain SSE, so it is the one to send.

## What follows

- The serve's streaming path sends an SSE comment at a fixed interval
  while a turn runs. This also lets the serve notice a client that has
  gone within one interval, where today a run can continue to the end
  for nobody.
- A non-streaming request has no such channel: the client's header
  timeout (also 300 s) applies and cannot be held open.
- Separately from the timeout, two-round builds on this rig run past
  five minutes mostly in the code-writer: three model calls a round with
  thinking on (#183 slice B).
