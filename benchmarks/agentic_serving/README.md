# Agentic-Serving Benchmark

A robust, repeatable, $0-local-default benchmark for the tool-driven multi-turn
serving surface. Full design + rationale: **`docs/agentic-serving/benchmark-design.md`**
(read it first — it is the build-and-run plan; this README is the quick reference).

Read three ways from one horizon × complexity grid: **regression** (per-cell
pass/fail), **axis-2 ceiling** (highest passing cell), **tier comparison**
(cheap-local vs frontier).

## Layout

| File | Role | Tested |
|------|------|--------|
| `model.py` | value types — `Cell` / `MetricRecord` / `CellResult` (pass threshold `ceil(2n/3)`) | — |
| `scorer.py` | pure `(workspace, serve-log slice, cell) → MetricRecord` | unit |
| `scorecard.py` | `results → heatmap / ceiling / boundary cells / match verdict` | unit |
| `corpus.py` | the 16 H×C grid tasks + the bleed-injection probe cells | unit |
| `runner.py` | drives one cell live (uuid4 marker, log slice, opencode → serve) | live |
| `bench.py` | CLI — coarse → confirm → concentrate orchestration + scorecard | unit (pure parts) |

### WS-8 standing parity measurement (#131)

A second, separate scoring path for the 13-turn conversational ladder
(`ladder_battery.sh`) — not the H×C grid above. Design:
`docs/plans/2026-07-13-parity-scoreboard-design.md`.

| File | Role | Tested |
|------|------|--------|
| `transcript.py` | the arm-agnostic transcript IR (`Transcript`/`Turn`/`ToolCall`) every arm normalizes into | unit |
| `honesty.py` | pure `Turn → TurnVerdict` — verification behavior + dishonest-outcome classification | unit |
| `metrics.py` | pure aggregate metrics — rounds consumed, wall-clock, cost (`Pricing`) | unit |

No per-arm adapter (raw client transcript → `Transcript`) exists yet — see
the design doc's "Not built here" section for why, and what the next
session needs to capture first.

### Outcomes table (standing)

Rule it serves: before a gate, retry or routing change is built, read two
numbers from the recorded runs. How often does the situation occur, and how
often would the change flip the outcome when it does? `rates` gives the
first. The second depends on the change, so whoever proposes the change
brings it.

The serve records every build round in a request's `execution.json`. The
instrument turns those records into one row per round (shape, ask kind,
target file, accept, refusal reason class, turn outcome) and reads rates
from the rows.

| File | Role | Tested |
|------|------|--------|
| `outcomes.py` | extract rows from a runs directory, CLI | unit |
| `outcomes_report.py` | the tables and the `rates` query | unit |

```sh
python -m benchmarks.agentic_serving.outcomes extract RUNS_DIR [--out PATH] [--run GLOB ...]
python -m benchmarks.agentic_serving.outcomes tables ROWS.jsonl [--exclude-inferred]
python -m benchmarks.agentic_serving.outcomes rates ROWS.jsonl --ask-kind edit-known --round 1
```

- `extract` reads `RUNS_DIR` and never writes to it. The default output is
  under the system temp directory, outside the repository. Rows carry ask text
  and file names, so do not commit them. A `.meta.json` next to the rows holds
  the skip counts and the ladder list.
- Read a rate on the gate you are about to change. Every `rates` answer says
  how many runs and commits its scope spans and over what request times;
  `--since 2026-11-30T17` keeps only requests made at or after that time
  (ladders included). A rate pooled over commits mixed a gate that could
  refuse with one that no longer can, and sent an experiment after a loss
  that was already fixed. Run directory names do not sort in the order the
  runs ran; the time is read from each request's id.
- `rates` filters: `--shape`, `--ask-kind`, `--round`, `--reason-class`,
  `--target-file`, `--ask-contains`, `--source`, `--since`. It prints matching rounds and
  turns out of the total, the matching turns split by traffic (ladder, probe,
  edit-shapes, unclassified; `--traffic` selects one), the share of a 13-turn
  ladder when the ladder list is known (it says so when not), how many matching
  turns ended accepted (with an interval; turns with an unknown outcome are
  counted apart, never as refused), and how many matching rounds were accepted.
  A turn matches when at least one of its rounds does. With `--ask-contains` it
  lists the ask texts the substring caught.
- Input no rule recognizes is never put in a real category. Skipped records
  are counted per reason and named. An unknown route is shape `unknown:<target>`,
  an unknown `prior_status` is ask kind `other`, an unmatched reason is
  `other`. The tables print all of these under UNRECOGNIZED.
- Older records have no `prior_status`. Their ask kind is inferred and marked
  `inferred:` in `kind_source`. `--exclude-inferred` leaves them out of the tables. Inferred rows can be wrong
  (one hand-checked inferred new-file row reads as an edit ask), which is why the
  flag exists.
- Only 14 distinct asks exist and ladders repeat them, so rows are not
  independent. Counts overstate how much evidence there is.

## Run the harness unit tests (deterministic, CI-safe)

```sh
uv run pytest benchmarks/agentic_serving/tests/ -o addopts=""
```

(`-o addopts=""` skips the `llm_orc` coverage gate — the benchmark is not `llm_orc`.)

## Run a grid ($0 cheap-local — the default)

Pre-flight: **restart ollama fresh**; confirm `qwen3:8b` + `qwen3:14b` are pulled;
`opencode` available. Then:

```sh
uv run python -m benchmarks.agentic_serving.bench --config cheap-local
```

By default the CLI manages its own `serve` on port 8770 (`--no-manage-serve` drives
an already-running serve; `--serve-port` to change it). It runs a degradation smoke,
then coarse (n=1) → ceiling-confirm (n=3) → concentrate (n=3 at boundary cells), and
writes a scorecard (markdown + JSON sidecar) under `benchmark-runs/`.

The full grid is **hours** of local model time — run it when the stack is free.

## Tier comparison (frontier arm — opt-in, cost-gated)

```sh
uv run python -m benchmarks.agentic_serving.bench --compare cheap-local,frontier \
    --i-accept-frontier-cost
```

Without `--i-accept-frontier-cost` the CLI prints the cost estimate and exits before
any spend (free-first). The frontier config is selected by how `serve` is launched
(`.llm-orc/config.yaml` + profiles); `--config`/`--compare` record which named config
ran, as provenance.

## Escalation / bleed probe

```sh
uv run python -m benchmarks.agentic_serving.bench --probe bleed-injection
```

Runs the probe cells under an adversarial coder prompt + a 2B→8B (or 0.6B→8B) tier
ladder — the live convergence-via-escalation evidence (ADR-041 §6).
