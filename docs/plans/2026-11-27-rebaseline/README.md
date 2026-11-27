# Re-baseline on the llama-server backend (2026-11-27)

Step 1 of the daily-driver tranche (`docs/serving-roadmap.md`, State):
T1 at r=5 and the 7-turn existing-repo probe, on current main, local
seats only. It is also #90's owed regression gate. No rows are recorded
here yet; this file is how to take them.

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

## What to record here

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
