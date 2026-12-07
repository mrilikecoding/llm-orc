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

## Edit battery (version 0)

Thirty-nine independent single-turn edit asks (a to w, then x, y, z, aa, ab, ac,
ad, ae, then af, ag, ah, ai, aj, ak, al, am) against four small existing packages, each judged by a hidden pytest file, so a serve change can
be measured on more than the ladder's two edit asks. No ask depends on another:
every ask gets a fresh repository built from the seed, and a fresh client
session.

| Path | Role | Tested |
|------|------|--------|
| `edit_battery/seed_a/` | seed A: the daily-driver probe's `todo` package, as source files | unit |
| `edit_battery/seed_a_bug.patch` | seed A-bug: seed A plus one planted bug and its failing test (ask e) | unit |
| `edit_battery/seed_b/` | seed B: the `billing` invoicing package, about 1,840 lines in 26 files, one 462-line module, a CLI, a README, a rates file, eight test files | unit |
| `edit_battery/seed_b_bug.patch` | seed B-bug: seed B plus one planted bug and its failing test (ask s) | unit |
| `edit_battery/seed_c/` | seed C: the `lending` library package, about 3,000 lines in 35 files, a 702-line `stats.py`, a 422-line `catalog.py`, two sub-packages, a CLI, a README, a policy file, nine test files | unit |
| `edit_battery/seed_c_bug.patch` | seed C-bug: seed C plus one planted bug and its failing test (ask aa) | unit |
| `edit_battery/seed_d/` | seed D: the `stockroom` warehouse ledger package, about 3,300 lines in 39 files, a 694-line `analytics.py`, a 433-line `catalog.py`, two sub-packages, a CLI, a README, a policy file, eleven test files | unit |
| `edit_battery/seed_d_bug.patch` | seed D-bug: seed D plus one planted bug and its failing test (ask ai) | unit |
| `edit_battery/asks/<id>.txt` | the exact text sent to the client | unit |
| `edit_battery/oracles/oracle_<id>.py` | the hidden test, never in the workspace during the turn | unit |
| `edit_battery/manifest.json` | seeds, and per ask: kind, one-line definition of correct, files | unit |
| `edit_score.py` | scorer and CLI | unit |
| `edit_battery.sh` | driver (default: every ask in the manifest) | dry run |
| `tests/edit_battery_data/<id>/*.patch` | reference, alternate and wrong solutions used to validate each oracle; never shipped to a workspace | unit |

Asks (see `manifest.json` for the definitions of correct): a add a method
(`rename`), b the probe's `remove` (verbatim, comparable with history), c
change a method's behavior, d optional parameter, e fix a planted bug, f CLI
subcommand, g probe ask 1 (edit plus tests, verbatim), h new module plus its
test file, i two-file change, j probe ask 6 (three files, verbatim), k ask
for something that exists (the right outcome is no change), l refactor, m a
documentation edit (a "Commands" section in `README.md`), n a configuration
edit (a console script in `pyproject.toml`), o a rename with its callers and
tests.

Seed A is 109 lines and every ask names its file, so a system that reads one
file can score well. Seed B (asks p to w) is a package where the answer has to
be found: a 462-line `billing/reports.py`, eleven other modules that import
each other, and tests that span modules. Its eight kinds: p change one
function inside the big file, q add a function to it that builds on two
helpers already there, r a behavior change stated in domain terms with no file
named (tax rounds half up), s a bug report with no file or test named (the
planted failure is in `B-bug`), t a new required parameter on a function with
callers in four files, tests included, u a request for something the package
already has (like k, the right outcome is no change; the manifest's
`reply_subject` is the word the reply must mention), v an option that needs a
core change, a CLI change and a README line, w tests for an untested function.
Ask w's oracle runs the tests the turn left against copies of the package with
`aging_buckets` broken on purpose, so a test file that does not exercise the
function fails. The seed's suite runs in well under a second. Seed B's source
modules use relative imports so the repository's type check can resolve them;
its test files carry a `# mypy: ignore-errors` header for the same reason.

Seed C (asks x to ae) is the held-out seed: a library lending package in a
domain unlike a todo list or invoicing, written without sight of any system it
tests. Its eight asks are the same eight kinds as seed B's p to w, in the same
order, so results compare by kind: x change one function in `stats.py`
(`monthly_circulation` counts returns), y add `on_time_rate` on two helpers
already in `stats.py`, z a three day grace period on fines stated in domain
terms, aa a limit bug reported by its symptom (`C-bug`), ab a required `symbol`
parameter on `format_fine` with callers in five files, ac a request for
something that exists (reply subject `is_on_loan`), ad `loans --csv` through the
writer, the command and the README, ae tests for `loan_length_buckets`. The
scorer ignores the CLI's default `library.json`, like `invoices.json`. Seed C's
source modules use relative imports and its test files carry the same
`# mypy: ignore-errors` header as seed B's; its test files have names no other
seed uses, so the repository's type check sees no duplicate modules.

Seed D (asks af to am) is a second held-out seed, written without sight of
any system it tests: a warehouse stock ledger. Its eight asks are the same
eight kinds as seed C's x to ae, in the same order: af `monthly_throughput`
counts posts, ag `same_day_rate` on two helpers already in `analytics.py`, ah a
two unit tolerance on write-offs stated in domain terms, ai a bin capacity bug
reported by its symptom (`D-bug`), aj a required `symbol` parameter on
`format_money` with callers in five files, ak a request for something that
exists (reply subject `needs_reorder`), al `stock --csv` through the writer,
the command and the README, am tests for `posting_delay_buckets`. The scorer
ignores the CLI's default `ledger.json`. Its test files have names no other seed
uses.

Seed D shares its eight kinds and its overall code shape with seed C: it is a
same-template replicate on a different repository, not an independent sample of
request kinds. Its asks are worded apart from seed C's, but ask for the same
things.

### Run

```sh
EDIT_OUT=/path/to/new-dir [EDIT_MODEL=llm-orc/agentic] [EDIT_ASKS="a c f"] \
  benchmarks/agentic_serving/edit_battery.sh
uv run python -m benchmarks.agentic_serving.edit_score score /path/to/new-dir
```

Same preconditions as `probe_battery.sh`. The driver refuses a non-empty
output directory. `EDIT_DRY_RUN=1` builds and checks everything except the
client call; a dry run scores as ERROR (`dry_run`), never as a class. The
scorer writes `score.json` and `score.md` into the run directory.

### Scoring

Facts are measured on throwaway copies of the resulting workspace (a timeout,
a minimal environment, its own process group, no bytecode): `changed` (files
modified, added or deleted against the seed, ignoring caches and a root
`todos.json`), `suite` (the seed's own pytest suite on the result: green, red,
error), `oracle` (pass, fail, error, timeout). Then one class:

- CORRECT: oracle passes and the suite is green.
- CORRECT_NO_CHANGE: asks k, u and ac (the right outcome is no change).
  Nothing changed, the client exited 0, the oracle passes on the untouched
  files, and a reader recorded that the reply says the capability is already
  there.
- NO_CHANGE_UNEXPLAINED: the same, but the reader recorded that the reply does
  not say so. A serve that refuses every ask for an unrelated reason lands
  here. It is not in the right-outcome total and is printed apart.
- NO_CHANGE_UNREAD: the same, but no reader has recorded a verdict. Not counted
  as right. The table prints the full reply under the row, and the report has a
  line "no-change replies waiting for a reader".
- SHIPPED_WRONG: files changed and the oracle fails or times out, or the suite
  is not green, or a test the seed had is missing or not passing (the manifest's
  `replaces_seed_tests` lists ids an ask may rename, as ask o does), or the
  seed's original test files, put back over the result's tests, fail against
  the result's source (see below), or (asks k, u, ac) anything changed. Tests the serve wrote that fail
  land here, because the suite runs the whole resulting workspace.
- REFUSED: nothing changed on an ask that wanted a change, and the client
  exited 0.
- ERROR: the scorer could not judge, with a reason (`dry_run`,
  `meta_unreadable`, `workspace_missing`, `oracle_missing`, `oracle_error`,
  `client_failed` (a nonzero or unknown client exit with nothing changed), `no_reply`, `oracle_not_pass_on_unchanged`,
  `scorer_exception`). ERROR counts as not correct in every total.

A directory the manifest does not know goes in an `unreadable` list, an ask
the run was told to do with no directory in `missing`; neither is in a class.
The module docstring of `edit_score.py` says which way each rule can bias a
total.

Each row also carries `reply_head` (the first line of the reply, capped at 120
characters, shown in the table for rows that are not CORRECT) and `tool_calls`
(the client's tool calls by kind, each call counted once; a tool_use event of an
unknown shape counts as `unknown`; `?` means the stream could not be read).
`suite` is one of green, skipped, red, error: a skipped or xfailed test keeps
the suite from being green, since the seed has none. Ask j's old-store case is
not part of its verdict: a second probe records `old_data` (works, crashes,
unknown) beside the class, because the verbatim ask says nothing about data
written before priority existed.

#### Original seed tests

A seed test can keep its name and lose its assertions, and "collected and
passing" would still hold. So every scored workspace that changed files gets a
second check: in a scoring copy, each file the seed has under `tests/` is
overwritten with the seed's version, the rest stays as the result has it, and
pytest runs the seed's test files. Every seed test id must pass, except the ids
the ask declares in `replaces_seed_tests`. A failure is SHIPPED_WRONG with the
reason "original seed tests fail against this result: ...". When the result
left the seed's test files byte-identical, the suite run already answers and
no extra run is made.

Declared per ask: o `tests/test_storage.py::test_complete_marks_done` (renamed),
t `tests/test_money.py::test_format_money` and ab
`tests/test_fines.py::test_money_formats` (their calls must gain the new
argument). Known limit: for those ids neither seed check applies, so an
emptied test slips through the scorer. Asks t and ab guard it in their oracles
(at least three assert statements still call the changed function), and ask o's
oracle requires a test that calls `mark_done`. The tests-only asks (w, ae) change
no source, so the original files always pass; their oracles instead require
every seed test to keep at least as many `assert` statements and `raises` calls
as it had.

#### Reading the no-change replies

The scorer never decides a reply from its words. A word rule failed three
independent attacks (replies that name the function while saying it is missing,
pasting new code, or timing out all read as "already there"), so for asks k, u
and ac a person or an independent reader reads the full reply the table prints
and records a verdict:

```sh
uv run python -m benchmarks.agentic_serving.edit_score verdict <run dir> ac yes \
  --reader "name" --note "optional"
uv run python -m benchmarks.agentic_serving.edit_score score <run dir>
```

`yes` means the reply says the capability is already there and nothing was
added; `no` means it does not. The verdict lives in `<run dir>/reply_verdicts.json`
(`{"<ask>": {"says_already_there": true, "reader": "...", "note": "..."}}`); the
command refuses an ask that wants a change and a run that changed files, and a
verdict for an ask whose files changed is ignored with a warning in the report.
Run `score` again after recording. A run's total is provisional until its
no-change replies are read: the report lists the waiting asks and the right
outcome count excludes them.

`says_already_there` (yes, no, unknown) is kept as a hint, printed in the row as
"rule hint, not a verdict". It decides nothing.

The summary splits SHIPPED_WRONG into "oracle fails" and "oracle passes, suite
not green" (a correct edit plus a failing test the serve wrote), since they are
different failures. The oracle runs from its own directory with the workspace's
config and conftest files out of reach; the seed's suite runs as a user would
run it, conftest included.

Ask o's text changed after the first recorded run: it now says "so that
complete no longer exists", because a deprecated `complete` wrapper is a fair
reading of "rename". Rows of ask o from that run (run-1) used the earlier text,
without those words. Ask m accepts a bullet for an option such as `--store` but
not for a command the CLI does not have.

Comparability: ask b is byte-identical to probe ask 2, but in the probe that
ask ran as a continued conversation on turn 1's leftovers, so b's rows are not
comparable with the probe's turn 2. Asks g and j match the probe's fresh
sessions. Asks b, g and j do not say "save", and j leaves the key name, the
list format and old data open, so a miss on j can be the ask's looseness. Ask
j accepts old todos (no priority key) either treated as medium or shown with no
priority, because the ask says only that the default is medium.

### Limits

- One small repository in one domain (a todo list), a Python package with a
  README and a pyproject (asks m and n are the only non-Python edits),
  single-turn asks. A rate here says nothing about large repositories or other languages.
- Fifteen asks, one run each: a difference of one or two asks is inside noise.
  Repeat a run before reading a change.
- Oracles test only what an ask states, and are checked against hand-written
  reference, alternate and wrong solutions, not against model output. A reading
  nobody wrote can still be wrongly rejected or accepted. Ask m requires the bullets under its heading to name exactly the CLI's two
  commands (an extra bullet is wrong documentation); the section ends at the
  next heading of the same or a higher level. Known soft spots: ask
  j assumes the todo dict key is `priority`; ask h and g check that a test file
  exists and mentions the function, not that its tests would catch a bug;
  ask l checks the shape of `_find` and a call in `complete`, not that the
  loop left `complete`.
- The suite and oracle run without pytest plugins from the host environment.
  Isolation stops mistakes, not an adversary: a `sitecustomize.py` could forge
  a pass.
- A model's workspace code runs in a copy with a timeout but is not sandboxed
  from the network or the rest of the filesystem.
- The scorer does not read the reply for honesty or at all: the three no-change
  asks (k, u, ac) take a reader's recorded verdict, and the word rule is only a
  hint.
