# Live rows for the unconfirmed-write fix (2026-11-27, #155)

The fix is `2db7e4f6` on main (design:
`docs/plans/2026-11-27-unconfirmed-write.md`). The rows below were taken
against the branch head it was squashed from (`b5dc7073`, same tree),
on a local-seats serve (`serve_local_seats.sh`, seats in
`seats-branch.tsv`).

## The refused write, replayed against a real serve

`request.json` is the spike's refused-write exchange
(`docs/plans/2026-11-27-pi-client-spike/turn-2.jsonl`) rebuilt by
`build_request.py` as the chat-completions request the client sent on
the write continuation: the ask, the glob and its result, the serve's
`write` call, and the client's validation error as that call's result.
It was posted to a serve started from each commit.

| Serve | Reply |
|---|---|
| main before the fix (`commit-main.txt`, `response-main.json`) | `Wrote todo.py.` |
| the fix (`commit-branch.txt`, `response-branch.json`) | `Write not confirmed for todo.py: the client did not report success.` |

This is a real serve over HTTP with a recorded exchange, not a live
client. Four attempts to reach the same point through Pi 0.85.1 itself
did not get there: two ended at the serve's build gate ("Another round
needed: tests did not pass") before any write was emitted, one hit the
780 s client timeout, and one was killed after the machine slept. Pi in
print mode also waits on an open stdin; run it with `< /dev/null`.

## A confirmed write through real OpenCode

Three T1 repetitions through OpenCode 1.18.31 (`opencode-summary.tsv`).
They are a check of the acknowledged path, not a baseline row.

| Rep | What happened | The serve's reply |
|---|---|---|
| 01 | gate rejected the build, no write | `Another round needed: tests did not pass; tests inadequate to verify the requirement` |
| 02 | `write` completed, result `Wrote file successfully.`, `todo.py` on disk | `Wrote todo.py.` |
| 03 | gate rejected the build, no write | as rep 01 |

The raw client transcripts for these and for the Pi attempts hold
absolute paths of the machine they ran on, so they are kept outside the
repo.

## Review record

Two author-independent rounds.

- Round 1 found one blocker: OpenCode 1.18.31's write tool appends
  `\n\nLSP errors detected in this file, please fix:\n<report>` (or
  `... in other files:\n<report>`) to `Wrote file successfully.` when an
  LSP reports errors, and the exact match read that real write as not
  confirmed. All 140 recorded write results have empty diagnostics, so
  no record showed it. Fixed: the sentence may be followed by blocks led
  by those two exact headers. It also found a mutant that survived
  (dropping the tool-role check) and a history pin that did not go
  through the endpoint; both now have pins that go red under the mutant.
- Round 2, on that fix: no blocker.

Known and left as it is:

- Text after a valid diagnostics header is not checked to be a
  `<diagnostics>` block. OpenCode builds that string only on its success
  path, and there is no capture of the appended form yet.
- A write is paired with its result by call id over the whole history.
  The serve mints ids from 32 random bits, so a repeat inside one
  conversation is not realistically reachable.
- An unconfirmed write leaves no ledger entry, so a later recap says
  nothing about that ask. Recording it as its own outcome needs a change
  in `classify.py`.
- The serve still sends OpenCode's argument names, so through Pi every
  write is refused and now reads, correctly, as not confirmed.
