# Client effects as engine nodes: the first slice

Design note, 2026-12-01, main `47372272`. It rests on two spikes (branches
`spike/client-effect-node` and `spike/engine-2`, each with a note under
`docs/plans/`). Line numbers are for main at that commit.

## Why

A turn often needs client round trips (read, write, run). Today each request
runs `serving.yaml` once and where the turn stands is re-derived from
rendered text by `classify.py` and `chain_plan.py`. The direction: a round
trip is a node of a declarative shape, so a new flow is YAML plus small
script nodes, and the serve observes the environment through the client.

## First flow: run a command and report

Today: `run_signal` comes from the task (classify.py:3164-3174);
`has_run_block` is a regex over rendered context (:3175); CHAIN_RUN picks
`need-run` or `run-verdict` from it (chain_plan.py:171-180, rows near
:327-344). The command is `pytest -q` plus named test files
(classify.py:385-393), emitted as `{"run": cmd}` (emit.py:234-237) with a
random id `call_{uuid8}` (serving_ensemble_caller.py:1534-1541). On re-entry
the run output is rendered as `[ran ...]` blocks (:945-987), checked against
`_RUN_COMMAND_RE` (:238), and `run_verdict.py` parses the text. The only
command registry is that regex, so "Run ruff check on the project and report
what it finds" finds no structural signal and a model decider picks a seat
(probe ask 5: prose, or a gated build whose tests shell out to ruff).

Why this flow first: no model node sits upstream of the effect, so it needs
no memo; it needs suspension across one `dispatch:` only, the one
`serving.yaml` already uses for every seat (:123-129), which is a real
composition test; it replaces text-derived state (`has_run_block`) with an id
lookup; it closes #124's measured gap; existing batteries observe it (ladder
turn 11 and probe ask 4 guard regressions, probe ask 5 is the new
capability). It retires little code (about 40 lines); the fix chain keeps
`need-run`, `run-verdict` and `[ran]` rendering until it moves too.

The fix chain is the second flow (it needs the memo, `key: path` and write
effects together). The scratch-verified edit is third (loop suspension, the
memo, a real workspace copy).

## Decisions

1. The command registry lives in engine code. Each template runs on the
   user's machine and is a reviewed change. A project file can feed the same
   type later.
2. Suspension is a status on the node result (a seventh outcome), plus an
   I/O context attached to the executor (ledger in, pending calls out). A
   status is visible to node times, artifacts, the turn trace and parents;
   the spikes' side channel was not.
3. "Run the tests" moves onto the new shape in the same slice. Collapsing
   CHAIN_RUN needs it, and ladder turn 11 and probe ask 4 become the
   regression guard.

## Engine

1. `outcome.py`: `Outcome.SUSPENDED`, not ok, not blocking, not neutral;
   `compute_outcome` maps status "suspended" to it; `stamp_outcome` sets
   `has_errors` false. `result_types.py:36`: the status gains "suspended".
2. Suspension rule in `EnsembleExecutor._partition_by_guard`
   (ensemble_execution.py:649-700), before `should_run`: a node with any
   SUSPENDED dependency is recorded suspended. It precedes the cascade rule
   (guard_evaluator.py:28-30), `on_dependency_failure: run` and `when:`;
   otherwise a join after a pending effect runs on partial input.
   `serving.yaml`'s shape, form_gate and emit are all
   `on_dependency_failure: run` (:141, :151, :160) and must suspend.
3. Config (`schemas/agent_config.py`, parsed in `parse_agent_config`
   :170-191 before the script check; added to the AgentConfig union):

   ```python
   class ClientEffectAgentConfig(BaseAgentConfig):
       client: Literal["run"]            # read, write, glob later
       command: str                      # registry name, literal or "${dep.field}"
       args: dict[str, Any] | str = Field(default_factory=dict)
       key: Literal["args", "path"] = "args"   # "path" reserved (deferred)
   ```

   `${}` is resolved at the phase layer the way `DispatchResolver` sets
   `dispatch_resolved` (dispatch_resolver.py:22-38). At load, a literal
   `command` must exist in the registry.
4. Type-dispatch sites: `_execute_agent` (ensemble_execution.py:1144-1160)
   routes to `ClientEffectRunner`; `_determine_agent_type`
   (agent_dispatcher.py:174-186) returns "client"; `_get_agent_timeout`
   (:310-327) returns None; `DependencyResolver`
   (dependency_resolver.py:110-164) returns "" for it.
5. `core/execution/effects.py`: `EffectCall(id, kind, args)`,
   `EffectRecord(id, kind, args, result)`, `EffectContext(ledger, turn_salt,
   pending)`, `effect_id(salt, node_path, args)` = `"call_fx" +
   sha256(...)[:24]`, `EffectPending`. The context is attached to the
   executor and passed to child executors the way the node sink and loop
   recorder are (ensemble_execution.py:1123-1141, :380).
6. `ClientEffectRunner`: render the command through the registry, compute
   the id; not in the ledger: append to `pending`, raise `EffectPending`; a
   record whose kind or args differ from what was issued: `{"done": true,
   "untrusted": true}`; else `{"done": true, "command", "output"}`. With no
   context attached (CLI or MCP invoke) the node fails with a clear error.
7. `_run_agent` (agent_dispatcher.py:252-264) catches `EffectPending` ahead
   of `except Exception` and returns status "suspended".
8. `dynamic_dispatch_runner.execute` and `ensemble_runner`: after the child
   runs, a SUSPENDED child record raises `EffectPending` before
   `terminal_failure_summary` (a pending child otherwise reads as success).

Invariant: `pending` is non-empty exactly when some node is suspended.

## Registry

`core/execution/effect_commands.py`: a closed table (name, template, typed
params) and `render(name, params)`. Entries: `pytest` = `pytest -q
{paths*}`; `ruff_check` = `ruff check {paths*}`, paths default `["."]`. One
param type for now, a list of relative paths: no spaces, quotes, `$;|&`,
`..`, leading `/`, or leading `-` (so `--fix` cannot be passed). A model
never supplies command text.

## Serving

- Routing stays in classify and chain_plan. CHAIN_RUN becomes one row:
  `run_signal` to target `run-command`. `run_signal` is a function of the
  task only and disjoint from the fix chain, so request 2 routes as request
  1 did. An intent table shared with the shape
  (`scripts/agentic_serving/_commands.py`) widens it ("ruff" to
  `ruff_check`). `has_run_block` and `_run_run_verdict` go.
- Shape `run-command.yaml`:

  ```yaml
  agents:
    - {name: select, script: scripts/agentic_serving/command_select.py}
    - {name: run, client: run, command: "${select.command}",
       args: "${select.args}", depends_on: [select], when: "${select.ok}"}
    - {name: verdict, script: scripts/agentic_serving/command_verdict.py,
       depends_on: [select, run]}
  ```

  `command_verdict` reuses `run_verdict._verdict` for pytest (ladder turn
  11's wording is unchanged) and adds a ruff reader.
- Caller: `_serve` (:1790-1850) builds the context from the turn's messages,
  attaches it, and returns the pending calls before `_serve_outcome`;
  `_outcome_chunks` (:1512) turns them into tool calls with the deterministic
  ids; `_resumes_turn` treats a latest assistant message whose calls all
  carry the `call_fx` prefix as a continuation; `_run_blocks` (:973-987)
  skips those ids.
- `web/serving/client_effects.py` owns what is client-specific: the ledger
  from messages (after `_latest_user_index`, :316-328), the turn salt
  (digest of the boundary user message and its ordinal), the kind to tool
  table (moved from the caller, :84-110) and neutral to client argument
  names. The engine sees kinds and neutral args only.

## Deferred, and additive on this

The memo (wraps `_execute_agent` for model and child nodes); effects in
loops (ids already differ by iteration through the node path); read, write
and glob kinds (widen the Literal, add mappings, bypass the write ack);
`key: path`; fan-out with effects; a project-declared registry; a second
client's argument names; the scratch-verified edit.

## To settle by running

Whether the client keeps a `call_fx<hex24>` id verbatim; whether its run
result carries the exit code; whether ruff is on PATH in the probe fixture
(if not, the verdict says so); whether the client asks permission for ruff;
whether `shape.py`, `form_gate.py` and `emit.py` pass the new kind through;
what the turn trace says for a suspended record.

## As built (engine half)

Line references in the Engine section matched the code at `47372272`. Where
the code differs from the text above:

- The node has no `key` field: only `args` is built, so a second value would
  have been accepted and ignored. Add it with `path`.
- Suspension also covers a node whose `when:` reads a suspended node it does
  not depend on (`GuardEvaluator.is_suspended`); otherwise the guard reads
  `None` and records a plain skip with nothing pending.
- `effect_id` hashes salt, node path and the neutral args (`{"command":
  <rendered>}`); the kind is not hashed, a record of another kind
  fails the node (next bullet). The path comes from `_effect_path`, not `_node_path`: the
  latter is only passed to children when a node sink is attached.
- `${}` forms are resolved in `DispatchResolver.resolve_targets`. The
  literal-command check is in `EnsembleLoader._validate_dependencies`, not
  the config model. A client node's input is `""`, set in
  `enhance_input_with_dependencies` (`_compute_agent_input` is at the
  complexity limit).
- `raise_if_suspended` (effects.py) is what the dispatch and ensemble runners
  call. Any suspended node of the child run suspends the parent node.
- Loops: a loop body that directly holds a `client:` node raises "not
  supported yet"; a loop iteration's child executor gets no context, so a call
  nested deeper fails as having no client.
- A suspended run's result and saved record have `status: suspended` (a run
  with no suspended node is unchanged), `has_errors` as the failures say,
  no deliverable, and `pending`: a list of `{"id", "kind", "command"}`, also on
  the context. Each suspended node is `{"response": null, "status":
  "suspended", "outcome": "suspended", "has_errors": false}`.
- Node times report `suspended` for the effect node and each suspended node.
- A record at the call's id whose kind or arguments differ from what the node
  issued FAILS the node ("the recorded result does not match the call that was
  issued"); nothing from the record is passed on, dependents cascade as after
  any failure, and `pending` stays empty. Not re-issued: the id hashes the
  call, so a different record there is forged or corrupt, and re-issuing under
  the same id would meet the same record on every run. This replaces the
  `{"done": true, "untrusted": true}` success of the first build.
- `fan_out: true` on a `client:` node is refused at load ("not supported yet"),
  reasons below. A `client:` node that depends on a fan-out node is allowed.
- A `${node.field}` in a client node's `command` or `args` must name a node of
  an earlier phase (checked at load, with the phase computation `when:` uses).
  At run time a node whose `command`, `args` or `dispatch:` reference names a
  suspended node is suspended. `dispatch:` gets no load check: existing test
  ensembles (closure, preflight) name a node of the same phase there, and
  refusing them would change ensembles without effect nodes.
- A fan-out with any suspended instance is gathered as `suspended` (in
  `FanOutGatherer`, so it holds for `ensemble:`, `dispatch:` and any other
  instance kind). A mix of failed and suspended instances is suspended with
  `has_errors` true: the answer is still owed, and a failed aggregate would
  cascade its dependents and run `on_dependency_failure: run` handlers on
  input that is still incomplete. Once answered, the aggregate reads as a
  straight-through one (success, partial or failed). The aggregate's
  `response` is the list of instance responses (`None` for a suspended
  instance). `fan_out: true` directly on a `client:` node stays refused: the
  gatherer now handles it and ids differ per instance (`run[0]`, `run[1]` are
  in the node path), but the instance's chunk never reaches the command, so
  N instances ask for the same command N times.
- Output validation (`validation:`) is skipped for a suspended run, as the
  deliverable is, and a node with no response (failed, skipped, suspended) is
  left out of the outputs validated. Before this, a failed node with a
  `None` response aborted `execute` with a pydantic error; `_run_validation`
  is identical on main, so the root cause predates the branch.
- A suspended `ensemble:` or `dispatch:` node whose child run has a failed
  node keeps the child's result as its `response` (an ordinary suspended node
  has none) and has `has_errors` true; the parent run's `has_errors` is true.
  The node's status and outcome stay `suspended`.
- A run can be suspended and have errors at once: a caller tests
  `status == "suspended"` before `has_errors`.
- `EffectContext` requires a non-empty `turn_salt`: an empty one would give the
  same ids on every turn.

Known limits, no code in this slice:

- The runner cannot know what the client actually ran. The record's kind and
  arguments are whatever the serving caller sets, so a caller that copies the
  expected arguments into a record vouches for it.
- A model node upstream may choose the registry name and the paths. `pytest` on
  a chosen path runs any test file on disk.

## As built (serving half)

- `web/serving/client_effects.py` owns the ledger, salt and tool mapping; the
  caller calls `attach`, `outcome`, `effect_chunks` and `legacy_only`. Only the
  bash candidates and `client_tool` moved (the fix chain's run still builds its
  call in the caller). The caller's read-token projection is 34,820 of 35,000.
- Ledger: an assistant call with the `call_fx` prefix joined by id to its tool
  message, after `_latest_user_index`. The record's args are
  `{"command": <what the assistant call carried>}`, so an edited echo fails the
  node. A call with no result is absent, so it is issued again, same id. Salt:
  sha256 of the boundary message's ordinal among user messages and its text.
- A suspended run sends its `pending` calls with or without errors (tested
  before `_serve_outcome`). A mismatched record ends the turn with the shape's
  verdict text; with no text of its own the caller says "Refused: the client's
  answer does not match the command that was issued, so nothing was reported."
- A latest assistant call with the prefix resumes the turn whatever its
  arguments look like. `turns.jsonl` gets `status: suspended` and `pending`;
  `turn_end` in `node-times.jsonl` said `completed` for any return, now `suspended`.
- `run_signal` is `_commands.intents(task)` non-empty (the phrasings moved there
  from classify); `has_run_block` left `SignalBundle`. The run-command decision's
  `dispatch_input` is the ask alone. Paths go through the registry's `render`,
  stricter than the old `[\w./-]+`: a `..` or `-`-led segment gives "Nothing was
  run" (`FILE_RE` already drops a leading `../` or `/`). Two commands in one ask
  select nothing. The call's `description` is "Run pytest" or "Run ruff".

To settle with a real client: the id kept verbatim, the exit code in the result,
ruff on PATH and its permission prompt, and ruff's output layout (both read).

## As built (review fixes)

A whole-branch review ran probes through the real `serving.yaml` with a fake
client. Six fixes, each pinned through the real scripts or the real caller.

1. Ruff reader. A pass is `All checks passed!` as a whole line, with no whole
   line `Found N error(s).` and no failure line (`ruff failed`, `error: ...`,
   a traceback; ruff's documented failure output is the first two, verified
   with ruff 0.15.0). A `Found` line wins over everything. Else the reply is
   "could not read a ruff summary" with the tail.
2. Re-issue. In `client_effects.outcome`, a suspended run sends its calls
   unless the turn holds a tool result that is not in the ledger and belongs
   to a run-shaped call, an effect call or no call, or a pending id was issued
   earlier in the turn and a tool result follows it. A call with no result
   after it is still sent again, same id. A ledger result no node used (an old
   id, after the salt shifted) is ignored, so a boundary shift re-issues once
   and never reuses the stale result. The reply is `UNMATCHED_TEXT`.
3. Orphans. `_tool_result_ack` calls `client_effects.orphan_text`: a last tool
   result with an effect id, or any last result when the turn holds no
   assistant tool call at all, gets `UNMATCHED_TEXT`. This also changes the
   legacy path for a result with no call (it was echoed raw); a result after
   an assistant call of another shape is still echoed. The ledger reads in
   message order: a result before its call is not an answer, and the first of
   two results for one id is the answer.
4. Select. `_commands.mentioned` (no sentence window that a dot in a file name
   can close) counts commands; two means refusal. `_commands.targets` takes
   path-shaped tokens (`::`, a trailing `/`, a leading `/`, `~`, `./`, `../`,
   or a file extension); `render` judges them whole; a directory with a
   trailing slash is that directory; a valid path of the wrong kind (not
   `test_*.py` or a directory for pytest, not `.py` or a directory for ruff)
   is refused. Any `-x`/`--opt` token and `ruff <sub>` other than `check` are
   refused. Routing: a ruff ask must lead with the run verb; pytest phrasings
   are main's.
5. Cap. `OUTPUT_CAP` is 4096, main's `_RUN_OUTPUT_CAP`. Main kept the tail and
   cut to the first whole line, and so does the ledger: the summary of pytest
   and ruff is last, and the readers parse it there.
6. No run tool. With tools advertised and none a candidate, the turn ends
   (the serve found no tool it knows how to run commands with, naming
   `bash`, `shell`, `terminal`, `Bash`); with none
   advertised the `bash` fallback stays.

Known limits, no code:

- The reused pytest reader (`run_verdict._verdict`, shared with the fix chain,
  not changed) reads only the last three non-empty lines for a duration-anchored
  summary and the latest wins. Measured: a failing summary followed by a later
  `3 passed in ...` line reports "3 passed"; `ERROR ...` lines or a traceback
  after a passing summary report "3 passed"; a traceback before a passing
  summary reports "3 passed"; a pass-looking line above a failing summary is
  read correctly ("1 failed"); a failing summary with more than three
  non-empty lines after it reports no summary and shows the tail.
- "don't run the tests" and "should I run the tests?" run, as on main.
- A bare directory word ("run ruff check src", "run the tests in tests/unit")
  is not a path: ruff checks the project (and says so), pytest runs everything.
  See "As built (selection rules)", which replaces item 4.
- A named non-test file in a pytest ask is context, as on main.
- A ruff ask not led by the run verb ("can you run ruff?") goes to the decider.
- `validation:` on a run with a failed node validates without that node
  instead of aborting (engine half).

## As built (selection rules)

A second review compared about 95 ordinary asks with main and found the token
heuristics of item 4 wrong both ways: "run tests/" and "run pytest -q" were
refused, a file name anywhere in a pytest ask ("run the tests, I think calc.py
is broken") was refused, and "run ruff check src" ran the whole project without
saying so. Free text parsed into targets by token rules is the wrong tool, so
item 4 is replaced by rules a reader can predict. `_commands.read_ask` is the
only reading of an ask; classify routes on its `command` and command_select
returns its paths or refusal, so the two cannot disagree.

- Which command: `ruff` when the word is in a run ask and `pytest` is not,
  else pytest; both words is "one command at a time". Routing is main's pytest
  phrasings and the verb-led ruff phrasing.
- Refused by name: a token starting with `-` (but `-q` in a pytest ask, which
  is what runs), `ruff <sub>` other than `check`, a token with `::`, and a path
  the registry's `render` refuses, in a plain sentence naming the path.
- Paths: pytest takes main's named test files plus tokens ending in `/`; ruff
  takes tokens ending in `.py` or `/`, else the whole project. After a leading
  `./` and a trailing `/` are stripped nothing is rewritten. Other words are
  context.
- A ruff run on the whole project says so: "Ran `ruff check .` (the whole
  project): ...".

Asks that main's routing never sent to a run (a build verb such as "fix", "code"
or "update" in the ask) still do not route: "run ruff check --fix" and "run
ruff check on the code and the tests" go to the build path as they did.

A model seat filling the closed form (command, paths) is the intended
replacement for the rules once the engine's model-output memo exists; the
registry would still judge every path.

## As built (selection cut back)

Three review rounds each found the ask-reading rules wrong on ordinary asks in
new places (` -- ` refused as an option, "ruff linter" as a subcommand, "run the
tests, I changed src/" narrowing the run, `w/` read as a directory, a URL
ending in `/` as a path, `std::vector` as a node id, negated paths run as if
wanted, some stated ruff paths honored and others dropped). Token rules that
decide targets from free text do not converge, so the rules above are replaced
by the least that is safe. `_commands.read_ask` is still the only reading;
routing is unchanged.

- pytest ask: exactly main's command, `pytest -q` plus the test files main
  names (`_commands.test_files_to_run`, which classify's `_run_test_command`
  now calls). A name the registry's `render` refuses is refused by name.
- ruff ask: always `ruff check .`, no path read. The reply keeps "(the whole
  project)". Refused: the two words `ruff format`, and `ruff` with `pytest`.
  "run the tests and ruff" runs ruff only; the reply names what ran.
- Not honored: any ruff target; pytest directories, options and node ids, as on
  main. Pinned by a 150-ask parity corpus against main's classify.
- A model seat filling the closed form (command, paths) is the planned
  replacement, once the engine has the feature it needs; the registry would
  still judge every path.

This section replaces "As built (selection rules)" and item 4 above.
