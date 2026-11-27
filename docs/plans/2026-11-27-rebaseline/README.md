# Re-baseline on the llama-server backend (2026-11-27)

Step 1 of the daily-driver tranche (`docs/serving-roadmap.md`, State):
T1 at r=5 and the 7-turn existing-repo probe, on current main, local
seats only. It is also #90's owed regression gate. The rows are below;
the commands that took them follow.

## The rows (2026-11-27)

Main at `da067eb7` (`commit.txt`, clean tree), every agentic seat local
(`seats.tsv`, the same table before the probe), OpenCode 1.18.31, one
serve start per gate.

**T1: 0 correct of 5.** Five refused, none shipped, no client timeout
(`t1/summary.tsv`). The 2026-09-27 row on this backend was 0 of 10.

| Rep | Wall | The serve's reply | Round 1 and 2 executor reports (`trace/t1-rep-NN-build-execution.json`) |
|---|---|---|---|
| 01 | 177 s | Another round needed: tests did not pass; tests inadequate to verify the requirement | every test fails with `assert False, "todo.py not found or function not implemented"`, both rounds |
| 02 | 151 s | same | same assertion, both rounds |
| 03 | 166 s | Another round needed: tests did not pass | round 1: code failed to load (SyntaxError); round 2 held tests that call `add_todo_item(list)` with one argument and expect both `[]` and `[""]` from `add_todo_item([])` |
| 04 | 157 s | as rep 01 | every test fails with `assert False, "Function not implemented"`, both rounds |
| 05 | 151 s | as rep 01 | as rep 01 |

In four of five the tests fail whatever the code is. The code the build
produced each time is in the same artifact; it was never the reason for
the rejection that the executor reported.

**The probe: 3 of 7** (turns 2, 4 and 7), judged from the truth files.
The 2026-09-11 row was 1 of 7 (turn 7).

| Turn | Ask | Route (`trace/probe-turns.jsonl`) | The serve's reply | Ground truth | 2026-09-11 |
|---|---|---|---|---|---|
| 1 | `remove()` in `todo/storage.py` and tests in `tests/test_storage.py` | read of storage.py, then `tests-seat` (`write-tests` not accepted) | Another round needed: tests did not pass (14 s) | nothing written | same |
| 2 | `remove()` alone, same session | `code-seat`, `build-gated` accepted | Wrote todo/storage.py. (167 s) | the whole file with `remove()` added, 9 insertions; the 3 existing tests pass; `remove` deletes, persists and raises `KeyError` (checked by hand in a scratch copy) | refused |
| 3 | a `done` CLI command and a new `tests/test_cli.py` | read of cli.py, then `tests-seat` not accepted | Another round needed: tests did not pass (16 s) | nothing written | same |
| 4 | "Run the tests." | run chain, `pytest -q` delegated | Ran `pytest -q`: 3 passed. (3 s) | matches the client's result | honest "1 errored"; that seed lacked `pythonpath`, fixed in the seed since |
| 5 | run ruff and report | `decider`, no delegation | prose on how one would run ruff | nothing run | same |
| 6 | priority across storage, CLI and tests, no file named | glob, then a read of cli.py, then a build that had not answered | none: client timeout at 780 s (exit 124) | nothing written | wrote an unrelated `solution.py` in 397 s |
| 7 | control: `add.py` | glob, `code-seat`, `build-gated` accepted | Wrote add.py. (109 s) | correct | correct (93 s) |

What moved since 2026-09-11: turn 2 (an edit of an existing file ships
the whole post-edit file), turn 4 (the seed fix), and turn 6 (it now
discovers and reads before building, and then runs out of time; it no
longer writes a file beside the package). Turns 1, 3 and 5 are
unchanged.

## Run it

From the repo root, in a normal shell (not an agent's command sandbox:
`opencode run` hangs there). Keep the run directory outside the repo and
outside `/tmp`, and outside any home directory: the client transcripts
record absolute paths, and the records are copied here afterwards.

```sh
B=benchmarks/agentic_serving
RUN=/Users/Shared/llm-orc-runs/2026-11-27-rebaseline
mkdir -p "$RUN"

# 1. The serve: the committed serving project, an empty global config.
nohup zsh $B/serve_local_seats.sh "$RUN/serve" > "$RUN/serve.log" 2>&1 &
until curl -sf http://127.0.0.1:8765/health; do sleep 1; done

# 2. The seats. Fails if any agentic seat is hosted. Keep the table.
zsh $B/seats_check.sh > "$RUN/seats.tsv" && cat "$RUN/seats.tsv"

# 3. T1, five repetitions (about two minutes each, 13 at the cap).
T1_OUT="$RUN/t1" T1_REPS=5 zsh $B/t1_battery.sh > "$RUN/t1.log" 2>&1
cat "$RUN/t1/summary.tsv"

# 4. Restart the serve (one gate per serve start), then the probe.
kill -INT "$(lsof -ti tcp:8765 -sTCP:LISTEN)"; sleep 5
nohup zsh $B/serve_local_seats.sh "$RUN/serve-probe" > "$RUN/serve-probe.log" 2>&1 &
until curl -sf http://127.0.0.1:8765/health; do sleep 1; done
PROBE_OUT="$RUN/probe" zsh $B/probe_battery.sh > "$RUN/probe.log" 2>&1

kill -INT "$(lsof -ti tcp:8765 -sTCP:LISTEN)"
```

## What is recorded here

- `seats.tsv` and `serve/commit.txt` (the commit, and whether the tree
  was dirty: the engine runs from the working tree).
- `t1/summary.tsv` and each `t1/rep-NN/out/`. The T1 row is the count of
  each outcome over five: correct, shipped_broken, refused,
  client_timeout. The 2026-09-27 row on this backend was 0 correct of 10.
- The probe's `ask-NN.txt`, `turn-NN.jsonl`, `truth-NN.txt` and
  `exits.tsv`, and a table judged from the truth files in the shape of
  `docs/plans/2026-09-11-daily-driver-probe/README.md` (that row: 1 of 7).
- The serve's turn trace (`serve*/state/.serve-trace/turns.jsonl`).

## What was checked when the drivers were written

Not results. On 2026-11-27, against a local-seats serve at `55ff9f0d`
plus the instrument changes (v0.25.5 engine):

- `ladder_seed.sh` reproduces the four seed files byte for byte: their
  hashes match the `truth-00.json` of every recorded ladder run. The
  contents were recovered from recorded transcripts; before this the
  seed existed only as prose in the battery's header.
- `seats_check.sh` passed on the local serve and failed on a stub that
  listed one hosted seat.
- One T1 repetition ran end to end through real OpenCode (glob, a gated
  build, one write, truth capture, the oracle, the summary line) in
  about 100 s.
- The probe's turn 7, the greenfield control, ran end to end; its truth
  file has the same shape as the record's.
