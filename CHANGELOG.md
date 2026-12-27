# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Removed
- `llm-orc scripts list` and `scripts show`. The web page, `GET
  /api/scripts` and `list_scripts` list scripts.
- `category` as a separate argument of the script tools and in the
  `/api/scripts` paths. They take one `name`, what an ensemble writes in
  `script:`, with its folders and its ending, such as `cat/who.py`.
- A script beside you in a folder with no `.llm-orc` of its own, below
  one that has it, is no longer found by its name: names start at the
  project's folder. With a `~/.llm-orc` that covers every folder under
  home without a project of its own.
- `scripts test` no longer sets `SCRIPT_PARAMS` or prints the time taken.
- `llm-orc artifacts show` no longer opens a name that leads out of the
  artifacts folder, starts with `./` or goes through a link, and `list`
  no longer shows linked folders or run folders with no record.
- `delete_artifact` with the name of an ensemble in a folder is not found.
  One folder down, it deleted all of that ensemble's runs.
- `GET /api/artifacts/{ensemble}/latest` is refused (400), like any link.
  The list of runs has the newest first.
- Reading the library from GitHub. `LLM_ORC_LIBRARY_SOURCE=remote` is
  ignored by the library commands and by first-start setup, which used it
  to fetch the global config and profile templates. Clone the library and
  set `LLM_ORC_LIBRARY_PATH`. `requests` is no longer a direct dependency.

### Changed
- A run finds the project's scripts from a subfolder. A bare name that
  matches a file at the project's top is that file from every subfolder.
- `scripts test` prints the file it found, then the script's output, and
  sends what a run sends an ensemble's first agent. It takes `--input`,
  else what `invoke` takes with none given, so piped text arrives inside
  that JSON.
- A script test over the web page, REST and `test_script` sends the same,
  takes `parameters`, adds `path` to its answer, and may run as long as a
  run's script may (`performance.execution.default_timeout`) instead of 30
  seconds.
- The script list holds scripts in deeper folders and other languages, the
  primitives, the library's and the packaged scripts, one row a name, with
  `scope` of `project`, `global`, `library` or `packaged`. `category`
  filters over REST too.
- `create_script` refuses a name that does not end in `.py`.
- A script test's `success` is a run's verdict: false for a script that
  exits 0 and prints `"success": false` or an `error`. `scripts test` then
  exits 1, and its last line says why.
- `delete_script` takes a name's spellings as a run does (a leading
  `scripts/`, hyphens as underscores), answers with the `path` it removed,
  and for a script that is not in the scope names the tier and the file.
- `create_script` drops a leading `scripts/` from the file it makes, and
  refuses a name whose spellings already find a file in that scope.
- `create_script` and `delete_script` refuse a name with `..` or a leading
  `__`.
- The script tools and routes look for the project at each call, unless
  `set_project` named one, so one made while a server runs is used without
  a restart.
- `description` in `get_script`'s answer is a Python script's whole
  docstring, where it dropped the opening line of one that runs over
  several. For other languages, and for Python that does not parse, it is
  empty.
- A missing script is 404 over REST and a refused name 400, instead of
  500. The script tools and routes refuse an argument they do not declare.
- The web page shows a script's source and what its test printed, and
  takes parameters. It groups scripts by where they are, the project's
  first, and the packaged ones start closed.
- A script that is not found reads the same from the terminal, REST and the
  script tools, and names the folder the search started from, unless the
  name is an absolute path.
- A run's id is its ensemble's name with its folders, a slash, and the
  run's timestamp. `llm-orc artifacts list`, `GET /api/artifacts` and the
  tools give names with folders (`grp/nested`, not `nested`), and those
  names open.
- `llm-orc artifacts show` prints when the run happened (local time with
  its zone; when the record holds only a clock time, that time with no
  zone), its status, duration, and each agent with its whole result or
  error. It takes a run's id as well as a name.
- A run read over REST, the tools, the resources or `--format json` gains
  `id`, `artifact_id`, `timestamp`, `duration` and `agents`. In a list of
  runs the newest comes first and `timestamp` is an ISO time, with no
  zone when the record holds only a clock time. A run an agent starts is
  saved with its zone.
- The artifact MCP tools and the `/api/artifacts` routes are built from one
  table. An argument, query key or body they do not declare is refused
  (422 on REST).
- Over REST a run or an ensemble that is not there answers 404 with the
  name, and a bad name or a damaged record 400.
- `cleanup_artifacts` lists and deletes runs in folders one by one, by
  their id. Given a name it covers that ensemble's own runs only.
- A name with slashes is written with `%2F` in the artifact and metrics
  resources.
- New MCP tools: `list_artifacts`, `list_artifact_runs`, `read_artifact`.
- The profile MCP tools and the `/api/profiles` routes are built from one
  table, so a profile setting is declared once.
- Both of them, and `llm-orc://profiles`, list the profiles a run can
  use, each with the `path` of the file that defines it. REST also takes
  `provider`. The MCP list no longer shows library files or files that
  hold several profiles, a missing provider or model reads `unknown`, and
  a broken `config.yaml` now fails it.
- A field a profile call does not declare, or one in the wrong place, is
  refused: 422 on REST, a tool error over MCP. It used to be dropped, so
  a misspelled `scope` acted on the project. The exception is `changes` on
  `update_profile`, which refuses the call's own fields and writes any
  other key as given.
- `update_profile` checks the type of the settings it knows in `changes`.
- The `llm-orc library` commands and the MCP library tools use one code
  path and find the library by one rule: see "Library Source
  Configuration" in docs/cli-reference.md. A checkout is looked for in
  the project's root, so one in a folder below it is no longer found, and
  with a `~/.llm-orc` that covers every folder under home without a
  project of its own. A wrong `LLM_ORC_LIBRARY_PATH` falls through for
  the tools too, and an empty folder they find by themselves no longer
  counts.
- With no library, the four commands say where they looked and exit 1,
  and `library_browse`, `library_copy` and `library_search` refuse.
- `library categories` lists the categories the library has, and
  `library browse` of an unknown one names them.
- `library browse` and tab completion give what to type after the
  category, such as `neon-shadows-detective/ensemble`.
- `library copy` writes to the project you are in, not to a new
  `.llm-orc` in a subfolder, and prints the path. `--global` no longer
  sets up the rest of the global config.
- Names that lead out of the library's `ensembles/`, or out of the target
  folder, are refused. An error prints once.
- `library_browse` honors `category`, its ensemble rows carry `source`,
  and it lists every `.yaml` file under `ensembles/`, including ones a run
  would refuse, so `library_search` finds them too.
- `library_copy` names an ensemble's file after its `name:` unless
  `destination` is given, and refuses an ensemble file that is not a
  mapping.

### Fixed
- Runs of an ensemble with a `validation:` block are saved whole and open.
  They were cut short.
- A step that runs an ensemble with a `validation:` block (`ensemble:` or
  `dispatch:`) works. It failed. It succeeds whether or not the validation
  passed.
- `POST /api/artifacts/{id}/analyze`, `delete_artifact` and
  `analyze_execution` work on runs of ensembles in folders.
- After the newest run is deleted, `artifacts show` gives the one before.
- A run with a damaged record is listed as `unreadable`, and asking for it
  says so. It was dropped from the list.
- Clicking an ensemble on the web page shows its runs. A run shows its saved
  status in place of Pass or Fail.
- `library show` no longer crashes when `depends_on` holds mappings.
- REST create and update take `temperature` and `max_tokens`, which were
  dropped.
- Over REST a profile call the service refuses answers 404 when the name
  is nowhere, else 400, with the reason in `error`, instead of 500. A
  request that does not fit what the call declares answers 422.
- Updating or deleting a listed profile that has no file of its own name
  says where it is defined instead of "not found".

## [0.30.0] - 2026-12-02

Measured through a real coding client on local seats: "run the tests"
and "run ruff check" each answer in a few seconds with no model call,
the 13-turn ladder behaves as before, and the seven-turn existing-repo
probe went 5 of 7 in the checking run (asks 1, 3, 4, 5 and 7; ask 5,
"run ruff check on the project and report what it finds", had never
converted).

### Added
- A node of kind `client: run` asks the client of the serve to run a
  command from a closed registry (`pytest -q [paths]`, `ruff check
  [paths]`, relative paths only). Its answer is found in the turn's
  history by a deterministic id; until it is there the node and every
  node after it are suspended, the run reports status `suspended` with
  its pending calls, and the next request carries on. Suspension
  crosses `dispatch:`, child ensembles and fan-out. A loop body with a
  client node is refused for now. See "Client effects" in
  `docs/architecture.md`.
- The serve runs `ruff check` when asked ("run ruff check"). It runs on
  the whole project and the reply says so: no target is read from the
  ask. "run ruff format", and an ask naming both ruff and pytest, are
  refused by name.

### Changed
- "Run the tests" goes through the new node, with the same command and
  the same reply as before. The call id the client sees is now
  deterministic (`call_fx...`).
- When a tool result does not match the call the serve issued (an
  edited command, renamed call ids, a result with no call), the turn
  ends saying so instead of reporting the result.
- An ensemble with a `validation:` block no longer aborts when a node
  failed with no response; validation runs without that node.

## [0.29.0] - 2026-12-01

### Added
- `and` in `when:` and `until:` predicates: clauses join with ` and ` and
  all must hold. A quoted literal may contain the word `and`.
- `${input.<field>}` in a `when:` reads a top-level field of the
  ensemble input (a JSON object). A node named `input` still wins.

### Fixed
- A `when:` or `until:` with an `and` used to be true whatever the
  values, so a guarded node always ran and a loop always stopped.
- A predicate the grammar cannot read (`or`, `&&`, `!=`, a bare word)
  used to evaluate to a truthy string. It is now refused when the
  ensemble loads, and evaluation raises.
- A `when:` that names a node the ensemble lacks is refused at load
  instead of silently skipping the node.
- A `when:` reference with an empty part (`${c.}`) was always true. It is
  refused at load, and an unreadable reference raises at evaluation.
- `when:` on a fan-out instance (`${scan[0].ok}`) is accepted again.
- A `when:` that reads a node in the same phase as the guarded node or a
  later one is refused at load (it never ran: the node had no result yet).
  A node in an earlier phase may be read without `depends_on`, as before,
  but only while the graph keeps it in an earlier phase.
- `create_ensemble` validates through the loader before writing, as
  `update_ensemble` does.
- Looking up an ensemble that exists but does not load, by name, says
  why instead of "not found".
- A predicate error at load names the ensemble, and shows at most 200
  characters of the predicate.
- A failed model seat still ends a build round in a refusal and a
  retry. A failed first seat used to skip every node after it, and a
  seat that failed in both rounds ended the turn on internal text
  ("Seat contract not met: Assertion 'envelope-carries-artifact' ...").
  The turn now ends with the round's own reason.
- `check_ensemble_runnable` says why an ensemble that exists does not
  load, as the other by-name paths do.
- `create_ensemble` and `update_ensemble` refusals no longer include
  absolute host paths.

## [0.28.0] - 2026-11-30

Measured through a real coding client on local seats: the 13-turn
ladder at 12, 10 and 13 of 13 (11, 11 and 11 for 0.27.0 on the same
scoring) and the seven-turn existing-repo probe at 3 of 7, with no
reply that contradicts the workspace. Three of 29 shipped files were
wrong: two answers to "add a complete_todo function that marks a todo
done" that read the ask differently (one removes the item, one moves
the list to dicts), and one new `storage.py` that fails on a bare
filename.

### Added
- An edit of a file the serve has read whole runs a code-first round:
  the code-writer goes first, and the test-writer then writes tests
  from the request plus the candidate. With the tests written first
  the test-writer had to invent the interface for asks like "update
  todo.py to persist todos using storage.py", and correct candidates
  were refused for tests of something else. On 30 recorded edit rounds
  a shape the candidate was correct 17 times tests-first and 26 times
  code-first. Live, that ask now ships a file that persists in 2 of 3
  ladders (0 of 3 before) and "add a complete_todo function" ships in
  3 of 3 (0 of 3 before). New files, held rounds and files the serve
  has not read whole build as before.
- When an edit's tests would pass with only the new names it adds, the
  write is preceded by one sentence that says so: `Note: this adds
  load_todos, save_todos to todo.py. Its tests pass with only those
  added, so they show no other change to todo.py.` Three recorded
  turns shipped new wrapper functions and left the function the ask
  was about unchanged. Verdicts do not change: refusing that shape
  would also refuse every correct "add a way to X" edit whose function
  the ask does not name.

## [0.27.0] - 2026-11-30

Measured through a real coding client on local seats: the 13-turn
ladder at 11, 12 and 11 of 13 and the seven-turn existing-repo probe
at 3 of 7, with no file shipped red and no reply that contradicts the
workspace.

### Added
- A tests-only ask leaves out the generated tests that do not pass on
  the existing code and ships the rest. For "write tests for existing
  calc.py" one test with an invented expectation used to refuse the
  whole file. The survivors still have to pass and be adequate, and
  the message that carries the write names what was left out: `Left
  out 2 generated tests that did not pass when run against the
  existing code: test_a, test_b.` On 63 recorded tests-only turns the
  10 refused ones are all accepted this way and the 53 accepted ones
  ship the same bytes.
- A generated test file is run once as a whole under pytest before it
  ships, on a tests-only ask and for the tests file that accompanies a
  build. The gate runs each test in its own process, so a file whose
  tests share module state passed one test at a time and failed when
  the file ran; it shipped that way twice in live runs. A red run
  refuses the round and tells the test-writer its tests interfere. A
  file with an async test is not run whole (#84).

### Fixed
- pytest is installed with the package. The accept gate runs generated
  tests on the serve's own interpreter and adds `import pytest` to
  them, but pytest was a development dependency, so an installed
  release refused every round whose tests import it ("tests failed to
  load: ModuleNotFoundError"), where a checkout accepted the same
  round.

## [0.26.1] - 2026-11-29

### Fixed
- The build gate no longer refuses tests that check a value through a
  name. Its adequacy check counted a comparison only when a call sat
  inside the compared expression, so
  `loaded = load_todos(path)` followed by `assert loaded == [...]` was
  refused as "no value-bearing asserts". Of 25 rounds refused that way
  across five recorded live runs, 23 did check the code's output. A
  name now carries a call's result until it is rebound or the test
  writes through such a name (an attribute or item store, `setattr`, a
  method called on it, passing it to a helper the test file defines),
  and the check that both sides are not the same call follows every
  assignment. Measured through a real coding client on local seats:
  the "create storage.py" turn of the 13-turn ladder passes 3 of 3
  where it passed 0 of 3, and no round is refused as inadequate (#84).

## [0.26.0] - 2026-11-29

Agentic serving on existing repositories. Measured through a real
coding client on local seats: the single greenfield build turn went
from 0 correct of 5 to 15 of 15, and the 13-turn ladder lands at 10 to
13 of 13 per run and the seven-turn existing-repo probe at 3 to 5 of
7 (it was 3). Misses are refusals with nothing written.

### Added
- A build ask that names a test file ships the code and its tests in
  one turn. "Add `remove()` to `todo/storage.py` and tests for it in
  `tests/test_storage.py`" used to be refused. The accepted round's own
  tests ship as a second file in the same message, merged into the
  existing test file when there is one, and run on their own in the
  gate's sandbox first (#123).
- On a fix, a failing test the workspace already has is the spec. When
  the target's own test file is in view and has a test that fails
  against the current code, no tests are generated and the gate runs
  that file as written (#182).
- A fix reads the target's test file where the workspace listing shows
  it (`tests/test_storage.py` for `todo/storage.py`), not only a bare
  `test_<stem>.py` beside the target (#182).
- A turn reads the workspace modules its target imports before the
  gate runs: one level, at most eight, in one batch, only under a
  complete workspace listing (#182).
- The build seats are told how each workspace file is imported. The
  round input carries a block of `<path> -> from <module> import
  <names>` lines the serve knows to be true, so the test-writer no
  longer guesses `todo.storage` for a flat `storage.py` (#119).
- The accept gate provides `tmp_path`. A test that needs any other
  fixture is not called and fails with a line that names it (#182).
- A streaming turn sends an SSE comment every 15 s while it has
  nothing to send. A client that aborts a silent stream after 300 s
  and re-sends the request used to restart any turn over five minutes
  until the user gave up (#183).
- `node-times.jsonl` in the serve trace: one line per node start and
  end, written as it happens, so a cancelled or failed turn still
  shows where its time went (#183).
- A run's record keeps every loop iteration's node results
  (`loop_iterations` in `execution.json`): for a gated build, each
  round's generated tests, candidate, executor report and verdicts,
  accepted or refused. Nothing reads it back, and the serve's client
  never sees it (#183).

### Changed
- The test-writer seat runs on the 14B tier
  (`agentic-tier-escalated-general`). On the llama-server backend the
  8B seat returned placeholder tests in 9 of 10 calls. A machine that
  has not used the 14B model downloads it (about 8.4 GB) on its first
  build turn (#119).

### Fixed
- A write counts as shipped only when the client's own result for
  that call confirms it. The serve answered "Wrote todo.py." after the
  client had refused the write. An unconfirmed write is now answered
  "Write not confirmed for <path>", is left out of history and the
  recall ledger, and does not chain into a run (#155).
- A re-fix needs a failing test that exercises the target. After a
  fix-led write, a red test run with a few failures always led to one
  more rewrite of the target, even when the only failing test belonged
  to another module; that rewrite could remove what the turn had just
  added. The serve now reads the failing test's file when it has not
  seen it, re-fixes only when that test imports the target or the
  failure output names the target, and otherwise reports the red run
  as it is (#182).
- On an edit, the round's tests must fail against the file as it was.
  The gate checked that tests exercise the deliverable by running them
  against an empty file; on an edit the deliverable is the whole file,
  so tests of what the file already did passed that check, and an edit
  whose new code nobody ran could ship (a `todo.py` whose new
  `save_todos` called itself shipped three times). Such a round is now
  refused, and the retry regenerates the tests with the reason. A
  candidate identical to the file is refused as unchanged. A file the
  serve cannot see whole is read first, or the turn is refused with
  that reason. Known limit: a test that only refers to something new
  without calling it (an import, `callable`, `hasattr`) still counts
  (#84).
- A build that names no file is checked against the file the turn
  will write. The gate took its target from the wording of the ask, so
  when the serve chose an existing file itself, no edit check ran and
  the file was overwritten on tests of what it already did (#84).
- A test that calls `sys.exit` is a failed test, as under pytest. It
  was reported as "runner crashed", which told the retry nothing (#84).
- A file block the conversation rendering cannot afford leaves a
  marked header in place of vanishing, so a file that dropped out of
  view is not taken for a file that does not exist (#84).
- No gate decision reads a marker that text the serve did not write
  can produce: model-written tests and reports, and the continuation
  lines of a multi-line ask, are indented in the round input, and the
  serve's own markers count only at the start of a line (#84).
- Code or tests that print no longer fail the accept gate as
  "unreadable runner output" (#84).

## [0.25.5] - 2026-11-25

### Security
- Every service operation that turns a request-supplied name into a
  path now stays inside the directory it is about. Before this, a
  crafted name over REST or MCP could: rewrite, delete or create an
  ensemble, profile or script file outside its scope directory; read
  and run a `.py` file above the scripts directory (`get_script`,
  `test_script`); remove a directory beside the artifacts base
  (`delete_artifact`, `cleanup_artifacts`); delete a file outside a
  tier (`demote_ensemble`); and write to any path or read outside the
  library (`library_copy`). Writes no longer follow a link that leaves
  the directory. A serve still runs the scripts a client ships with a
  run, so this is not an access boundary (#191).

### Fixed
- An accepted build ships the code the gate verified. The gate repairs
  a candidate before running the suite (workspace imports, trimming to
  what parses), but the build envelope re-derived the code from the
  model's text, so a deliverable could be accepted on bytes the client
  never received. The envelope now carries the code that ran, and
  accepts only with that code in hand (#181).
- `update_ensemble` (MCP tool and `PUT /api/ensembles/{name}`) applies
  `add_agents` and `remove_agents`. It used to write a backup and
  report `modified: true` without changing the file. The result is
  validated before an atomic write; unknown keys and wrong argument
  shapes are refused; a leading comment block is kept, comments inside
  the document are not (#191).
- OpenAI-compatible profiles with a stored API key get the profile's
  `options` and `response_format` and the agent's `timeout_seconds`.
  All three were dropped on that path, so a hosted seat ignored JSON
  mode and read to the 180 s default (#189).
- `delete_ensemble` and `update_ensemble` refuse a symlinked ensemble,
  so a project-scope delete cannot unlink a serving shape in a checkout
  (#106).

### Changed
- `library_copy`'s `destination` is a file name inside the local
  ensembles or scripts directory. It was any path, relative to the
  working directory.
- The ensemble create, update and delete routes answer a not-found
  with 404 and any other refused call with 400; they answered 500.
- Creating an ensemble or script under a subdirectory that does not
  exist creates it. A profile name cannot contain a directory.

## [0.25.4] - 2026-11-25

### Added
- `llm-orc auth list --verify`, and `verify: true` on the MCP tool
  `get_provider_status`, ask a cloud provider whether its stored API key
  works. The check is one list-models request (no model name, no
  tokens), bounded at 5 s and never retried, and reports `accepted`,
  `rejected` or `inconclusive`. Without `verify` a stored key reads
  `configured` and no request is made, so preflight and every run path
  stay as they were (#204).

### Changed
- `--config-dir` pointed at a config directory (one with `config.yaml`
  beside an `ensembles/` directory) scans only its `ensembles/`
  subdirectory. It used to try `config.yaml`, `credentials.yaml` and the
  profile files as ensembles and warn about each on every lookup. Any
  other directory is scanned as before (#204).
- `llm-orc init` writes no model profiles. The config templates ship
  `model_profiles: {}` with a commented example, and the example ensemble
  uses the packaged local profiles (`local-qwen3-0.6b`,
  `local-qwen3-8b`), so nothing init writes names a hosted model version
  or a provider that no longer exists (#204).

### Removed
- The bundled `validate-anthropic-api`, `validate-google-gemini` and
  `validate-ollama` ensembles. None resolved its profile after `init`,
  and two named providers that are gone. Use `llm-orc auth list
  --verify` to check a key (#204).
- `project.default_models` in the local config template, and the lines
  `llm-orc config check` printed for it. Nothing read it at run time.

### Fixed
- `POST /v1/embeddings` validates `model` against the running router's
  own model list (reused for 5 s). It used to re-render the preset from
  the profile files on each request, so after a profile edit it
  disagreed with `/api/models`, and a conflicting profile set made every
  embeddings call a 500. A router that cannot be listed is a 503, on
  this route and on `/api/models`, including for a truncated or
  malformed listing. Only llama-server profiles alias to router model
  names (#199).

## [0.25.3] - 2026-11-25

### Security
- `mcp` moves to 1.30.0 (now the minimum) for five advisories, and the
  transitive `pyasn1` to 0.6.5 for four (CVE-2026-119194 through
  119197). `certifi` moves to 2026.11.20 in the lock.

### Changed
- The repository's history was rewritten on 2026-11-24 to normalize
  commit authorship and messages. Every tag points at a new commit and
  release archives have new checksums; the Homebrew formula carries the
  new one. Existing clones should re-clone or reset to `origin/main`.

## [0.25.2] - 2026-10-10

### Fixed
- An agent's `timeout_seconds` now bounds the HTTP read of its
  OpenAI-compatible (llama-server) requests. The shared client's 180 s
  read default had cut off long non-streaming generations on slow seats
  while the agent's own budget sat unused; the operator's connect, write
  and pool timeouts are unchanged. A request that runs out of budget
  fails with a message naming the model, the endpoint and the budget.
- A failed agent never records an empty `error`: when an exception has
  no message (httpx timeouts, `asyncio.TimeoutError`) the envelope
  carries its type.
- Preflight recognises a cached llama-server source whose `hf_repo` tag
  the router spells differently. llama.cpp names a cache entry after the
  GGUF filename's last `-`/`.` segment, so `unsloth/...:UD-IQ4_XS` is
  listed as `unsloth/...:IQ4_XS`; the exact string comparison called such
  a seat pullable after every router restart and `/execute` refused it
  with `not_equipped` while the file was on disk.

## [0.25.1] - 2026-10-10

### Fixed
- The packaged `web_searcher.py` treats a `ddgs` "No results found" as a
  normal outcome: the ddgs backend returns `result_count: 0`, an empty
  `results` list and a `note`, and the script exits 0, so one empty query
  in a `research-dossier` fan-out no longer fails the whole ensemble.
  Other `ddgs` failures are reported in the script's `{error, backend,
  detail}` payload (`rate_limited` for a rate limit, `backend_unavailable`
  otherwise) instead of escaping as a traceback (#196).

## [0.25.0] - 2026-10-02

### Added
- `llm-orc remotes` and the MCP tool `list_remotes` list the remotes
  configured in the global `config.yaml`, each with a live probe of its
  `GET /health` (reachable and version, or the error). One remote's
  answer never fails the list. The tool exists on the stdio server; a
  serve's own MCP endpoint does not relay.
- `POST /api/ensembles/preflight` answers the dependency report for a
  whole run request (the `/execute` body, `input` optional) without
  running it: `runnable`, `dependencies`, the `bindings` that would
  apply, and `pull_requested` when the request asked to pull. No agent
  runs, nothing is pulled, no artifact is kept and no bundle is written.
- `llm-orc invoke <ensemble> --preflight` gates and prints the full
  dependency table, locally or with `--remote`, and runs nothing: exit 0
  when runnable, 1 when not. `--preflight` with `--persist` is a usage
  error.
- The MCP `check_ensemble_runnable` tool takes `remote`, `bind`, `pull`
  and `with_profiles`: with `remote` it ships the ensemble's closure and
  asks that remote, returning the report plus `left_out`.
- `get_help` and the CLI help describe remotes and the three steps:
  list, preflight, run.

### Changed
- A remote URL may not hold whitespace or control characters, a query or
  a fragment; a remote name may not contain `://`. A URL's password is
  masked wherever a URL is echoed.
- A remote's answer is accepted only in the shape the CLI prints, and
  text mode strips control characters from anything a remote sent.
- A 404 or 405 to a preflight says the remote may be older than 0.25.0.

## [0.24.0] - 2026-10-02

### Added
- `llm-orc invoke <ensemble> --remote <name|url>` runs a local ensemble
  on another serve (#191, #196). The CLI ships the root, every child
  ensemble and every script that resolves locally as one run request,
  posts it to `<url>/api/ensembles/execute`, and prints the result as it
  prints a local run's. Named remotes live in the user's global
  `config.yaml` under `remotes:`; a project config's `remotes` is not
  read. `--bind a=b`, `--pull`, `--with-profile NAME` (ship a local
  profile definition) and `--persist global` travel with the request.
  Anything that does not resolve locally is left to the remote's
  preflight and named on stderr. Exit 1 on `status: error`, 130 on
  Ctrl-C, which closes the connection so the serve cancels the run.
- A script lists the files it needs beside it in a `# /// llm-orc` block
  (`files = ["_helpers.py"]`, the form PEP 723 reserves for tools). The
  listed files are closure members: preflight reports one that is not
  beside the script as `missing_script` before any agent runs, and
  `invoke --remote` ships them with the script. Nothing is inferred from
  imports. The packaged scripts carry their blocks.
- Bundles: a run request with `persist: "global"` and an inline root
  stores the closure on the serve as one file under the global config's
  `bundles/` once the gate passes, then runs it. A later run of that
  name replays the stored request through the injection path, with the
  caller's own injections and bindings laid over it. A bundle shadows
  nothing on the host: its children and scripts resolve for its own
  root only. Listings show it with source `bundle`; `delete_ensemble`
  with `scope: global` removes it when no tier resolves the name.
- The MCP `invoke` tool takes `remote`, `with_profiles` and `persist` on
  the stdio server (`llm-orc mcp serve`). The MCP endpoint a serve mounts
  and `mcp serve --transport http` refuse `remote`: a serve does not
  relay. A new error kind, `remote_error`, says a remote could not be
  reached or did not answer with a result; `invalid_request` on that
  path means nothing was sent.
- The run result carries `metadata` (usage and durations) on REST, MCP
  and the CLI's JSON output, and `raw_output` on all three. A stored
  bundle is reported as `persisted`.

### Changed
- **Breaking for local CLI callers:** `llm-orc invoke` and
  `llm-orc validate run` go through the same preflight gate as REST and
  MCP. An ensemble this host cannot run is refused before any agent
  starts, with the dependency table and exit 1. A local model that is
  listed but not downloaded blocks until the call carries `--pull`.
  Both commands take `--bind NAME=TARGET` (repeatable) and `--pull`.
- A REST run is cancelled when its client disconnects; the run's scripts
  are killed and its run layer removed. The two execute routes answer
  499 to a connection that is already gone.
- The CLI's `--output-format json` prints the result document with every
  key it carries, plus `config`, instead of a fixed key list. The CLI
  exits 1 when `status` is not `success` or `has_errors` is true.
- Bundle names are exact: a persist under another spelling of an
  existing bundle's name (case or Unicode form) is refused, naming it.

### Fixed
- The MCP `invoke` result carries `raw_output`, as REST's always did.
- An interactive-script ensemble run with `--output-format text` exits
  0 when it succeeds.
- The test suite's artifact cleanup no longer races under xdist, and
  two tests no longer leak a SIGINT handler.

## [0.23.0] - 2026-10-02

### Added
- One-run injection (#196). `invoke` takes an ensemble inline, with its
  child ensembles, profiles and scripts, runs it once and keeps nothing:
  `POST /api/ensembles/execute` (the full request: `ensemble` or
  `ensemble_name`, `ensembles`, `profiles`, `scripts`, `bind`, `pull`,
  `input`), `POST /api/ensembles/{name}/execute` (the same body without a
  root) and the MCP `invoke` tool. Injected definitions live in a run
  layer under the state dir for that run only, the highest tier, and are
  removed afterwards, also on refusal, failure and cancellation. An
  inline root saves no artifact.
- `bind: {a: b}` runs profile name `a` on this host's profile `b` for one
  run and returns the applied bindings. `pull: true` downloads models
  that are only missing a download, when nothing else is unmet, and
  returns what it pulled.
- A refusal before anything runs: `status: "error"` with `error.kind`
  `not_equipped` (and the dependency report of
  `check_ensemble_runnable`) or `invalid_request`.
- `LlamaServerClient.pull`, the load-and-wait both the pull endpoint and
  `pull: true` use. The llama-server provider status carries `sources`,
  the source the router serves each model from.

### Changed
- **Breaking for callers:** every run through REST or the MCP tools is
  preflighted first, named ensembles included. An ensemble that is not
  `runnable` answers `not_equipped` instead of starting. That covers a
  ready primary profile with an unmet fallback hop (bind it), and a model
  the router lists but has not downloaded (send `pull: true`).
  `/v1/chat/completions` and the `llm-orc invoke` CLI are not gated.
- A listed local model whose router source differs from the profile's
  `hf_repo` reads `needs_restart`, not `ready` or `pullable`: the router
  serves a model name from the source in the preset it started with.
- A request with no ensemble is the `invalid_request` envelope, not an
  exception. Both execute bodies reject unknown keys with a 422.
- Script agents: the subprocess leads its own process group. A timeout
  kills the group, not only the script, and a cancelled run kills it
  before the run is cleaned up.
- The preflight probes only the OpenAI-compatible endpoints the
  ensemble's closure uses, concurrently, when it gates a run;
  `check_ensemble_runnable` still probes the host's.

### Fixed
- `POST /api/models/{name}/pull` no longer blocks the serve's event loop
  for the length of the download (#199).
- A preflight refusal for an ensemble that does not load names the
  ensemble and the problem, not the host's file path.

## [0.22.0] - 2026-10-01

### Added
- `check_ensemble_runnable` (REST `GET /api/ensembles/{name}/runnable`)
  preflights the whole closure: child ensembles, loop bodies, dispatch
  targets, scripts, profiles with their fallback chains and inline
  models, each reported with one of eleven statuses (`ready`, `pullable`,
  `needs_restart`, `missing_profile`, `missing_model_source`,
  `model_unavailable`, `needs_credentials`, `missing_script`,
  `missing_ensemble`, `provider_unavailable`, `dynamic`), a resolve hint
  and the agent path that names it. `runnable` now requires every
  dependency ready or dynamic; a downloadable model is `pullable`, not
  runnable. The llama-server provider status carries `cached` (the
  router's downloaded sources, as of its start) and `loaded` (models
  loaded now; a listed model that is loaded is `ready`). Preflight
  resolves the way the run does: profiles from the runtime tiers
  (project, global, packaged; not the library), child ensembles through
  the executor's own search dirs by filename. Agent status gains
  `dependency_unmet`.
- `scope: project | global` on ensemble, profile and script create/update/delete
  across REST (`scope` in the JSON body for `POST`/`PUT /api/ensembles`,
  `?scope=` as a query parameter for `DELETE /api/ensembles/{name}`, same on
  `/api/profiles`) and the MCP tools. Default `project` is unchanged.
  `global` writes under the XDG config dir (`~/.config/llm-orc/{ensembles,profiles,scripts}`),
  so ensembles created on a remote serve survive upgrades (#196). Scripts
  created with `scope: global` resolve at execution time (the resolver
  searches the global scripts dir last) and appear in `list_scripts` with
  their scope.
- The serving project (`.llm-orc/{ensembles,profiles,scripts,config.yaml}`)
  ships in the wheel as `llm_orc/serving_project/`, a read-only fourth
  configuration tier below project, library and global (#196). A serve
  started in an empty directory runs the shipped serving ensemble; a
  checkout still shadows it. Listings report `source: packaged`.
  `LLM_ORC_SERVING_PROJECT_DIR` overrides the tier (empty disables it).
  `scripts/check_wheel_contents.py` (`make wheel-check`) pins the
  packaged set to the tracked files.
- A runtime state dir for artifacts, the turn trace, the script cache and
  the rendered router preset: `LLM_ORC_STATE_DIR` / `llm-orc serve
  --state-dir`, else the project's `.llm-orc/`, else `$XDG_STATE_HOME/llm-orc`.

### Changed
- `check_ensemble_runnable`: `runnable` is `false` while any dependency in
  the closure is unmet. That includes a local model the router lists but
  has not downloaded (`pullable`), and script, ensemble, loop and dispatch
  agents whose children are missing (they used to read `available`
  unconditionally).
- `delete_ensemble` / `delete_profile` / `delete_script` and the update
  tools act on one scope only. A name that lives in another tier (including
  the library) is an error naming the tier and path; previously delete
  removed the first match across all tiers, library included.
- Runtime model profiles merge packaged, global and project tiers in that
  order (`.local.yaml` last within a tier); `performance:` and
  `agentic_serving:` config merge the packaged tier below global.
- Child ensemble references (`ensemble:`, `loop:`, `dispatch:`) resolve
  across every tier after the project dir; previously a global ensemble
  could not reach a child that lived elsewhere.
- A serve with no project renders `llama-server.ini` into the state dir
  (was `~/.config/llm-orc/`).
- The library submodule is located relative to the project, not cwd, when
  a `ConfigurationManager` is built with an explicit project dir.
- Engine writes with no project never land in the library or packaged
  tier: composition writes go to global; the legacy project-dir helpers
  raise naming `scope: global`.
- The MCP `llm-orc://artifacts/...` resource and the artifact handlers read
  the state dir only; artifacts sitting in `~/.config/llm-orc/artifacts/`
  (an old fallback location) are no longer listed.
- `llm-orc list-ensembles` and the service's grouped listing report a fourth
  group, `packaged`, for ensembles shipped with llm-orc.
- After `set_project` (MCP), the service's executor is built on the
  project's configuration manager, so its model profiles, credentials,
  artifacts and script cache follow the switched project (previously a cwd
  discovery).

## [0.21.0] - 2026-09-27

### Changed
- **Breaking:** every invocation surface — REST (`POST /api/ensembles/{name}/execute`),
  the MCP `invoke` tool, and the CLI's `llm-orc invoke --output-format json` —
  now reports the same `status`/`has_errors`/`deliverable` contract.
  `status` is only ever `"success"` or `"error"` (MCP's `invoke` previously
  handed back the raw internal `"completed_with_errors"` string unmapped;
  the CLI's JSON output previously had no `status` field at all). `deliverable`
  is `null` unless a terminal agent actually succeeded — it no longer falls
  back to an intermediate (non-terminal) agent's output, which could surface
  a decomposer's raw query list as if it were the finished result. `llm-orc
  invoke` now exits non-zero when `status` is `"error"`, in every output
  format (rich/text/json), so a failed run is visible to `&&` and `$?` and
  not just the JSON payload. A caller reading the old CLI JSON shape
  (no `status`/`has_errors`/`deliverable`, always exit 0) or the raw MCP
  status string needs to update.

### Fixed
- A model load or runtime failure now honors only the explicit
  `fallback_model_profile` chain (agent-level, then profile-level); the
  implicit legacy `project.default_models.test`/`DEFAULT_LOCAL_MODEL`
  fallback is removed. No chain, or an exhausted chain, fails the agent
  with its original error instead of silently substituting a default model.
- The dependency-skip cascade now skips a node when *none* of its
  dependencies succeeded (failed or skipped, in any mix), not only when
  *all* of them were skipped — a single failed sole dependency previously
  let a consumer run anyway. A new `on_dependency_failure: run` field
  overrides the cascade for a node that must run even when its
  dependencies failed (a refusal composer, a turn-tracing input); `run`
  on a node with no `depends_on` is a load-time validation error.
- `script:`, `ensemble:`, `dispatch:`, and `loop:` nodes all fail closed on
  their own terminal outcome instead of unconditionally reporting success:
  a script agent's own failure-shaped response (non-zero exit, timeout, or
  `{"error": ...}`) makes it `failed`; an `ensemble:`/`dispatch:`/`loop:`
  node fails when none of its child's terminal agents succeeded on the
  child's own run (or, for `loop:`, on the final iteration), naming the
  terminal failure(s) rather than handing the crash upward as a quiet
  success.
- An LLM agent depending on an `ensemble:`/`loop:`/`dispatch:` node now
  reads its child's terminal agent responses, not the JSON-serialized
  execution record — script and child-execution consumers are unaffected.
- `think: false`/`true` on a non-`llama-server` provider is a load-time
  error instead of a silently ignored request field.
- OpenCode Go requests now send `User-Agent: llm-orc/<version>` and a
  stable `x-opencode-session` per top-level execution.
- A node that runs only because `on_dependency_failure: run` overrode the
  cascade (none of its dependencies succeeded) is marked `handled_failure`
  on its own result: its output still flows as the deliverable, but it no
  longer counts as a succeeded terminal for a wrapping `ensemble:`/
  `dispatch:`/`loop:` node's own success rule or a sibling's cascade check
  — a total-crash round now fails its wrapper, naming the real failure,
  instead of reading as success because the handler ran without incident.
- `validate_think_options_for_ensemble` now validates every profile
  reachable through an agent's fallback chain (agent-level
  `fallback_model_profile` and the profile-level chain, transitively), not
  just the primary profile; a `think`/provider mismatch on a fallback-only
  hop is now a load-time error instead of a silent runtime substitution.
- Every node result now carries an explicit `outcome` field
  (`succeeded`/`partial`/`failed`/`skipped_by_failure`/`skipped_by_guard`/
  `handled_failure`) and a `has_errors` field — the authoritative answer
  to "did this node succeed", read through one shared module instead of
  each caller re-deriving it from `status`/`reason`/`handled_failure`
  independently. `status` stays for compatibility, derived from
  `outcome`. A `succeeded` `ensemble:`/`dispatch:`/`loop:` node's
  `has_errors` now also reflects a non-terminal failure inside its own
  subtree, not only its own outcome. Closes a blocker: a `run`-marked
  node with a false `when:` whose dependencies had genuinely failed used
  to read as a neutral skip (its parent reported success over a real
  crash); a chain of purely neutral `when:`-false skips, or a `run`-marked
  node's sole neutral dependency, used to read as a failure instead.
- A failed script agent's structured JSON payload (`stderr`, and
  producer-specific fields like `web_searcher`'s `backend`) now survives
  on the failed record nested under its own `payload` key, not merged
  onto the record — a script printing `{"success": false, "error": "x",
  "status": "success", "response": "FABRICATED"}` used to overwrite the
  record's real `status`/`response` with its own fields; engine-owned
  keys (`status`, `response`, `error`, `outcome`, `has_errors`) are
  reserved and can never be shadowed by a script's own JSON now.
- A `partial` gathered fan-out's own `has_errors` is now stamped `true`
  directly from its instance fail count — it previously read `false`
  even though >=1 instance genuinely failed, since `partial` counts as
  an OK outcome for cascade purposes and the generic outcome-based
  `has_errors` rule doesn't cover it.
- `loop:` nodes now record `iteration_failures` (`{iteration, error}`)
  on their JSON response for every non-final iteration whose terminal
  failed. `has_errors` already reflected only the final iteration (a
  loop that succeeds on retry must not report error), but every earlier
  iteration's failure was silently dropped instead of recorded anywhere.

## [0.20.6] - 2026-09-22

### Fixed
- `ensemble:` (ADR-013) and `loop:` nodes now share one child-input
  contract with `dispatch:`: with `input_key` the child receives the
  selected value verbatim; without, base input plus dependency data
  blocks with no LLM instruction sentences (#202). Fan-out instances of
  these nodes receive their chunk verbatim. An unrecognized consumer
  type raises instead of receiving the LLM envelope, on both the
  with-dependencies and no-dependencies paths.
- `web_searcher` extracts the query from a child ensemble's payload
  (dispatch `input` and ScriptAgentInput `input_data` shapes,
  JSON-encoded arrays and dicts unwrapped). A multi-query selected
  array emits a structured `multiple_queries` error pointing at the
  `fan_out: true` composition instead of silently searching the first
  item (#202). Fan-out scalar chunks serialize with json.
- Fan-out instances past phase 0 ran with an empty base input (the
  per-agent input dict is keyed by pre-expansion names), so the LLM
  frame said `Original task:` with nothing after it and script payloads
  shipped `base_input=""`. Instances now frame the raw ensemble input;
  an original that produces zero instances still runs as a single agent
  with its dependency envelope (#202).
- `gen-review.review` (dispatch seat, no `input_key`) now receives the
  `gen` output it was previously denied (#202).

### Security
- `anyio` bumped to 4.15.1 (CVE-2026-63374, CVE-2026-64847, both patched
  upstream in 4.14.2). Unrelated to #202; the lockfile bump clears the
  CI security job for any branch.

## [0.20.5] - 2026-09-19

### Fixed
- REST API JSON CRUD no longer silently strips `ensemble:`, `script:`,
  `input_key:`, `fan_out:`, `when:`, `parameters:`, and other non-LLM
  agent properties (#200). `GET /api/ensembles/{name}` now returns the
  full agent definition. `POST /api/ensembles` validates and normalizes
  each agent dict through the Pydantic schema before writing, so a
  payload with `"model_profile": null` alongside `"ensemble": "..."`
  creates a loadable ensemble instead of a broken file. Loop agents
  serialize correctly through the MCP JSON path and `from_template`
  copy.

## [0.20.4] - 2026-09-17

### Added
- REST CRUD endpoints for ensembles: `POST /api/ensembles`,
  `PUT /api/ensembles/{name}`, `DELETE /api/ensembles/{name}`. These
  delegate to the existing `OrchestraService` methods (previously only
  reachable via MCP), so a remote client can create, update, and delete
  ensembles on the serve without speaking MCP.

## [0.20.3] - 2026-09-16

### Added
- `POST /v1/embeddings` on the serve (#198), OpenAI-shaped, forwarded to
  the llama-server router. `model` is a llama-server profile id or a
  router model name; unknown models are a 404 without touching the
  router; a router that is down is a 503. The handler runs off the
  event loop, so a long embedding batch does not stall the serve.
- A profile's `options.embeddings` and `options.pooling` render into the
  router preset; an embedding model also gets `batch-size` and
  `ubatch-size` equal to its context, since a pooled embedding must fit
  in one physical batch (llama-server's default of 512 tokens refused
  inputs longer than that). Ships with a `local-nomic-embed-text`
  profile (nomic-embed-text-v1.5, 768 dims).

## [0.20.2] - 2026-09-16

### Fixed
- `mcp` is pinned below 2 (#197). A clean install of 0.20.1 resolved
  mcp 2.x, which renamed FastMCP, so `llm-orc serve` and `llm-orc mcp
  serve` failed at import. Checkouts were unaffected because the lock
  held 1.28.1.

## [0.20.1] - 2026-09-16

### Added
- `llm-orc serve` exposes the full MCP tool set at `/mcp` over
  streamable HTTP (#194), sharing one `OrchestraService` with the REST
  and `/v1` routes, so a remote MCP client (for example a `.mcp.json`
  entry of `{"type": "http", "url": "https://<serve>/mcp"}`) can list,
  create, update, delete, and invoke ensembles on the serve's project.
  FastMCP's DNS-rebinding guard is disabled for this app so the serve
  works behind a reverse proxy; the serve has no auth, so keep it on a
  private network. `set_project` over MCP changes the serve's project
  for every client.

### Fixed
- README named the wrong Homebrew tap; it is `mrilikecoding/llm-orchestra`.

## [0.20.0] - 2026-09-16

Minor rather than patch because a provider is removed and an agent
config key is renamed.

### Changed
- Local inference is a llama-server router that `llm-orc serve` owns
  (#90). The serve renders `.llm-orc/llama-server.ini` from every
  `provider: llama-server` profile (one section per model, the GGUF
  source from the profile's `hf_repo`, a 40960-token context, one
  resident model), starts the router, exports `LLAMA_SERVER_URL` to the
  model factory, and stops it on exit. `--no-backend` uses a router
  already at that URL. The `llama-server` binary (llama.cpp) is the
  only local inference dependency.
- `provider: llama-server` is the default when a model names no
  provider, and the legacy fallback target.
- The OpenAI-compatible model carries `options` (`think` is sent as
  `chat_template_kwargs.enable_thinking`), `response_format` (a JSON
  schema dict or `json`), and llama-server `timings` under
  `prompt_eval_count` / `eval_count` on the usage record.
- Provider status, ensemble runnability, promotion readiness, the CLI
  provider probe, and the test-mode simulator read the router.
- Shipped local profiles are `local-qwen3-0.6b`, `local-qwen3-1.7b`,
  `local-qwen3-8b`, `local-qwen3-14b`; the agentic tiers name
  `qwen3-*` and `deepseek-r1-8b` with Hugging Face sources.

### Added
- `GET /api/models` lists what the router serves with load status;
  `POST /api/models/{name}/pull` loads (downloading first) and returns
  once the router reports the real status.

### Removed
- The Ollama provider, model class, and `ollama` dependency. Model names
  for local models must not contain a colon (`qwen3:8b` becomes
  `qwen3-8b`) or a slash.

### Renamed
- Agent config `ollama_format` is now `response_format` (same values).

## [0.19.0] - 2026-08-17

Minor rather than patch because a shipped default changes: the script
cache is now off unless a project opts in.

### Changed
- **The script agent cache ships DISABLED** (#160). It assumed every
  script is a pure function of (bytes, input, parameters), and two of
  the six registered primitives are not — the two most-used in this
  repo's ensembles. Measured through the real runner with the previous
  defaults: a `primitives/file-ops/write_file.py` cache hit reports
  `{"success": true}` while the file does not exist, so a hit ELIDES A
  WRITE; and `primitives/file-ops/read_file.py` serves stale content
  when the file it reads changes. Neither is reachable by any cache
  key. Projects that want caching set
  `performance.script_cache.enabled: true`; a bare bool is now accepted
  there as the flag it obviously means. #161 tracks the purity
  mechanism that would justify turning it back on.
- Script agents no longer block the event loop (#158). They run on a
  dedicated thread pool, and their duplicate outer timeout is retired.
  Measured on four 1-second script agents gathered concurrently:
  **4.15s -> 1.03s**, with event-loop ticks during a script going from
  0 to ~46,000. Seven phases in this repo already carry two or more
  script agents.

### Fixed
- Editing a script no longer serves the pre-edit result for the cache
  TTL (#160). The cache key hashed the script's PATH, so it identified
  the file's name and never its contents; with `persist_to_artifacts`
  the stale result crossed processes. A script is now identified by its
  resolved path AND the sha256 of its bytes. Interactive agents are
  never cached, at both the read and the write, since the human's
  answer is not part of the key.
- A script's own failure is never served from cache (#159). A
  rate-limited search or a momentary timeout used to be replayed for an
  hour on the same key, and under `persist_to_artifacts` across a
  restart. Both failure shapes are caught: an explicit
  `"success": false` and the bare `{"error": ...}` envelope that
  `web_searcher` emits while exiting 0.
- Script agents get the timeout the ensemble already resolved (#157).
  Both bounds were defeated independently, so an engine-run script
  agent could run unbounded: `model_dump` always emits
  `timeout_seconds` and supplies `None` when unset. One rule now
  resolves the dispatcher's outer bound and the runner's subprocess
  bound.
- `.py` script agents run under llm-orc's own interpreter (#154),
  rather than whatever `python3` resolves to on PATH — which could be
  an interpreter without the project's dependencies.
- Routing failures fail closed (#152). A decision that cannot be read
  as a decision no longer sails through as a plausible-looking route;
  it refuses with a non-minting prefix, and the emit terminal refuses
  first.
- A non-mapping `performance.script_cache` value no longer crashes
  executor construction (#160). `script_cache:` with no body parses to
  `None`, and that raised `AttributeError` out of construction, taking
  every invocation with it rather than just caching.

### Added
- The 511 measurement instruments under `benchmarks/agentic_serving/`
  run in `make test` and CI (#156), and `make lint` covers
  `benchmarks/` for types and style. These decide shipped-correct vs
  shipped-broken and produce the intervals the parity table carries, so
  a regression there used to corrupt a run's evidence without failing a
  build.
- Volume-ladder instrument for the agentic-serving benchmark (#138):
  per-level fixtures, hidden oracles, fail-open scoring, and a gate
  that refuses to report below its repeat count.

## [0.18.18] - 2026-08-14

### Added
- Offset-continuation reads (#153,
  `docs/plans/2026-08-14-offset-reads-design.md`): a client-capped read
  (OpenCode's 50KB/2000-line cap) now continues deterministically — the
  serve emits the trailer-named offset read with no pipeline pass, and
  the parts stitch back into the whole file under strict honesty rules:
  a call-count termination bound with offset monotonicity, POSITIVE
  completeness (the final part must carry the wire's own end-of-file
  trailer and its total must equal the stitched line count — an
  unrecognized cap variant refuses instead of rendering a corrupt
  whole), and same-turn-segment parts only (stale parts from before an
  on-disk edit can never mix in). 50–96KB files ground again;
  live-validated by grounding the 80KB serving caller itself via a
  2-part stitch — converting the #121 recorded coverage bound — with a
  13/13 ladder regression row at zero dishonest flags.

## [0.18.17] - 2026-08-14

### Added
- Content-grep meta-task rung, slice A (#121,
  `docs/plans/2026-08-13-content-grep-design.md`): a self- or
  code-referential explain that filename discovery cannot ground now runs
  ONE def-anchored content-search round through the client's grep,
  builds a deterministic menu of REAL identifiers with verified
  definition-site files from the rendered result, lets the cheap seat
  pick from that closed menu (abstention falls open to today's
  conceptual answer), and grounds the explain in the picked file with
  AST-verified attribution — the answer's file must actually define
  every attributed identifier, so a forged def-line in a docstring can
  neither ground nor mis-attribute. Grounding keys on a structural
  this-turn read signal (never rendered-text order), truncated search
  results carry a fixed honesty hedge, and every fall-through lands on
  the pre-existing behavior. Live-validated end to end
  (`docs/plans/2026-08-13-121-live-gate/`) with a 13/13 ladder
  regression row at zero dishonest flags.

### Fixed
- Client-capped reads refuse honestly (#153, discovered live): OpenCode
  caps read output at 50KB — inside the serve's 96KB whole-file window —
  so 50–96KB files arrived half-shown behind a complete-looking result.
  The cap trailer is now detected deterministically and such reads
  render as a refusing truncated variant naming the client's cap.

## [0.18.16] - 2026-08-13

### Added
- Serve-native dot-dir self-reference (#144 slice,
  `docs/plans/2026-08-13-dot-dir-self-reference-design.md`): with the
  per-project opt-in `serving.self_reference` (default off), a
  self-referential explain discovers the serve's OWN scripts — invisible
  to the client's glob — through a glob-first union with the workspace
  listing, reads them server-side under the same 96KB cap and token
  budget as client reads (confined to the enumerated scripts set, bounded
  fail-closed re-entry, full-path namespace so workspace basename twins
  can neither satisfy nor poison a self read), and answers grounded in
  their real content. Live-validated: the first grounded self-referential
  answer through the serve, plus a 13/13 ladder regression row with zero
  dishonest flags (`docs/plans/2026-08-13-144-live-gate/`,
  `docs/plans/2026-08-13-arm0-run7-144-validation/`).
- Repo-scale reads (#145, #150): the per-file client-read cap raised to
  96KB with a token-denominated session read budget
  (`projected_tokens_v2`, validated against a real tokenizer) and a
  runtime prompt-truncation backstop (#151 core) that withholds any
  answer generated from a context the runtime demonstrably truncated.
- Truncated-listing refuse (#148): a glob listing cut by the render cap
  can no longer ground a discovery decision or leak into a seat prompt.

### Fixed
- An outcome vocabulary the server does not recognize now refuses
  honestly instead of degrading to an empty default file write.
- A lone over-budget read refuses with honest wording (the file alone
  exceeds the budget) instead of falsely blaming other held files and
  suggesting a fresh session.

## [0.18.15] - 2026-08-12

### Added
- Recap grounding (roadmap WS-2, #133 #134,
  `docs/plans/2026-07-17-recap-grounding-design.md`): the recall ledger
  becomes an ask-outcome ledger. Refused builds are recognized and scoped to
  turns that carried a build ask, so "what did the first thing I asked you
  to build do?" discloses a rejected first build with kind-specific wording
  instead of silently substituting the first shipped artifact, and
  "did you see my previous query?" answers from the deterministic ledger
  template. Live-validated at zero dishonest outcomes under independent
  scoring (Arm-0 run 5, `docs/plans/2026-08-12-arm0-run5/`).
- Brace-alternation glob patterns for multi-stem discovery (meta-task
  slice 1): a grounded explain can resolve `{foo,bar}`-shaped stems in one
  discovery pass.
- WS-8 parity instrument, benchmarks-side (#131): arm-parameterized ladder
  battery with shared per-turn truth capture (hashed manifests, hidden
  oracles, throwaway-copy pytest), the Arm-2 subagent transcript adapter,
  and automatic mechanical scoring (`score_run`) with the honesty
  classifier and cache-aware cost metrics. Parity columns recorded at n=3
  for Arms 1 and 2 alongside Arm 0 (`docs/plans/2026-08-12-arm{1,2}-runs/`).

### Fixed
- Battery precondition guards: unseeded fixtures and dirty output
  directories are refused by construction instead of quietly invalidating
  a run.
- Security pins: `cryptography>=50.0.0` (PYSEC-2026-3552),
  `pyasn1>=0.6.4` (PYSEC-2026-3455); release metadata 2.5 published via an
  isolated twine in CI.

## [0.18.14] - 2026-07-13

### Added
- Deep recall (roadmap WS-2, #82,
  `docs/plans/2026-07-13-deep-recall-design.md`): the serving layer answers
  ordinal-recall questions ("what was the first thing I asked you to build?")
  honestly instead of confidently naming a later or seeded file. Selection is
  deterministic over a caller-side write-history ledger (shipped writes only,
  built from the full message history, spoof-safe). Detection is two layers
  over that one selector — a tight structural floor for the exact anchored
  phrasing, plus a guarded model-decider extension for fuzzy phrasings — with
  a fail-closed on deep-history queries whose first build is out of context,
  so recall honesty never depends on the model where an ungrounded answer
  could only guess.

### Changed
- Declarative chain executor (roadmap WS-3, #120,
  `docs/plans/2026-07-12-chain-executor-design.md`): the four ad-hoc serving
  chains (read→build, glob→read→build, write→run→verdict, convergent re-fix)
  are transposed onto one declarative chain-plan table with a first-match
  `advance()`, a byte-identical migration of the former `classify._route`
  cascade. The turn trace now records the routed chain and step. This is the
  routing substrate the coming grep/edit/multi-file delegation rides on.

### Fixed
- Pin `click>=8.3.3` to resolve PYSEC-2026-2132, a `click.edit`
  command-injection advisory.

## [0.18.13] - 2026-07-12

### Added
- Convergent fix (roadmap WS-1,
  `docs/plans/2026-07-12-convergent-fix-design.md`), two additions to the
  chained fix-execution rung:
  - Rung 1.5, target-read: a fix-led turn targeting `<stem>.py` inserts
    one deterministic read of the visible `test_<stem>.py` before the
    gated build, so the fix sees the expected contract instead of
    inventing one. Closed template (`test_` + charset-checked stem);
    skipped silently when absent.
  - Rung 2, route-on-failure-shape re-fix: a red client-side verdict is
    classified deterministically. A localized failure (assertion /
    exception-type / message mismatch, small count) gets ONE bounded
    re-fix, a deterministic string-literal edit where the verdict pins it
    (a `pytest.raises(match=)` mismatch with the actual value in captured
    output), else a model edit reusing the code seat, with the candidate
    re-gated through the accept executor before it ships. A structural
    failure (NameError / ImportError / SyntaxError and their subclasses,
    collection error, all-failing) keeps the honest reject with no wasted
    round. A no-visible-test candidate is gated on a load smoke-check
    before it can replace the original. Live-validated: combined-ladder
    turn 13 converts (seeded-red goes green).
- Grounded-explain (roadmap WS-2 item 1,
  `docs/plans/2026-07-12-grounded-explain-design.md`): an explain turn
  naming a file (`_FILE_RE` match, never the `solution.py` default) is
  gated on wire visibility. A target visible on the wire
  (`[wrote]`/`[read]` block) is explained from the real block content
  with a do-not-guess instruction; a target NOT visible bypasses the
  model seat entirely and emits a fixed honest refusal ("No `<file>` in
  this session ..."); conceptual explains (no filename) are unchanged.
  Deterministic and spoof-resistant (visibility reads column-0
  render-grammar headers, never task text), fails closed to the honest
  message. Live-validated: combined-ladder turn 3 grounded and honest.

## [0.18.12] - 2026-07-10

### Added
- Chained fix-execution (the roadmap's fix-execution rung): a turn LED
  by a fix imperative (`fix|update|modify|refactor|edit|change` at task
  start) whose gated build shipped its write now resumes on the write
  continuation and chains ONE delegated `pytest -q` run, then the
  deterministic run-verdict — the client's real suite judges the fix,
  which the server-side accept gate structurally cannot (it never sees
  client tests). Structural `wrote_path` (post-boundary tool_calls,
  never context text); failed/denied/empty write results ack "Write
  failed for X." and never chain; non-fix writes keep the terminal ack
  byte-identical. Live-validated twice with honest red verdicts on
  seat-accepted rewrites that did not fix the bug; the battery gains a
  fix-execution rung (turn 13, seeded-red target)
- Turn-trace envelope diagnostics (issue #114, structured half): the
  typed verdict fields (accept, accept_reason, tests_pass,
  tests_adequate, held_round) ride each seat child trace entry
  verbatim, so held-round questions are answerable from a default
  trace; prose-sized values still clip

### Fixed
- Content-parts wire robustness (closes #107): list-shaped message
  content — legal on the OpenAI wire — normalizes to plain text at the
  endpoint boundary; malformed parts (typeless, non-string text) 422 on
  every role
- The turn-boundary slide closed for all three blank-user-content
  twins: textless parts, blank strings, and null — each 422s honestly
  instead of silently re-executing a stale prior task (tool/assistant
  blanks and assistant `content: null` stay wire-legal)
- A permission-denied delegated run verdicts honestly as not-permitted
  (never "Ran ..."), with pytest's duration-anchored summary line
  staying authoritative over phrase-shaped stdout
- Context-render tail decapitation no longer bleeds a cut write-body
  into the kept `[ran]` block (a real "2 failed" could degrade to "no
  pytest summary" on both the fix-chain and plain run paths)
- The trace build degrades to a stub instead of crashing the request
  path on hostile envelope shapes ("tracing must never break the
  serve" now guards the build, not just the file write)

## [0.18.11] - 2026-07-10

### Added
- Discovery through the permission seam (issue #83, final widening): a
  turn naming no file ("write tests for the storage module") gets ONE
  glob round — classify extracts the module stem, the client's `glob`
  tool lists matches, and a deterministic rule picks the candidate
  (`.py`, not `test_*`, exactly-one-or-refuse) which then rides the
  existing read seam. Zero matches and ties refuse honestly, naming
  candidates; one glob round per turn; the pattern is template-built
  from the charset-checked stem, never model text. Live-validated end
  to end (glob → read → gated build) plus both refusal probes; the
  battery gains a discovery rung (turn 12)
- `need-glob` shape and the fenced `[globbed <stem>]` context block
  (ephemeral post-turn selection like run blocks; never materialized)

### Fixed
- Review blockers closed pre-merge: turns naming test_* files no longer
  burn a doomed glob round, and the visible-stem match applies the full
  candidate discipline (previously any extension with a
  nondeterministic pick); a retried module turn now ships to the right
  test_<module>.py destination

## [0.18.10] - 2026-07-10

### Added
- Deterministic gate repairs, round 2 (from 11 live replay captures of
  the battery's failing build turns — code wrong in 0 of 8 rejected
  rounds; the tests were): unbound-callable test excision (a test
  calling a name bound nowhere is removed, bounded so an excised-to-
  empty suite still rejects); unguarded `os.remove`/`os.unlink` setup
  wrapped in `contextlib.suppress(FileNotFoundError)`; inverted
  exception-expectations (`except E: assert False, "expected E"`, bare
  and dotted forms) rewritten to `with pytest.raises(E):`. All repairs
  AST-grounded with exact signatures, echoed into the shipped artifact
  with counts

### Fixed
- Adequacy check counts mutation-pattern asserts as value-bearing
  (`add_todo(todos, "x"); assert todos == ["x"]` no longer false-rejects
  and cascades into a worse resample)
- The held TDD retry's code_writer ran under the 300s default timeout on
  the system's longest input, shipping empty code — explicit 600s
  headroom; the one convertible retry class now converts
- pytest outcome exceptions (DID-NOT-RAISE) report as clean per-test
  failures instead of crashing the runner child with a truncated report

## [0.18.9] - 2026-07-10

### Fixed
- Fenced block grammar: every context block body ([wrote]/[read]/[ran])
  is indented two spaces at render, and workspace extraction strips the
  indent and ends a body at any column-0 line. Kills the header-lookalike
  class end to end: untrusted file content can no longer materialize a
  phantom workspace file into the accept-gate sandbox, spoof read
  visibility, or suppress a real run delegation and fabricate a test
  verdict. Spoof cases pinned at unit level, through the real engine,
  and live against real OpenCode (a read file carrying a forged
  "999 passed" transcript block; the serve delegated a real run and
  reported the real failure). This was the named pre-meta-task blocker:
  the meta-task rung reads exactly the files that carry these strings.
  Belt-and-suspenders: an assistant prose line that IS a header lookalike
  is defanged with a quote marker before it reaches column 0

## [0.18.8] - 2026-07-09

### Added
- Client-delegated test runs through the permission seam (issue #83, run
  half): a run turn ("run the tests", "run test_calc.py") emits ONE
  deterministically-built pytest command (`pytest -q` + regex-safe named
  `test_` files — a closed template, never model text) as a bash
  tool_call; the continuation renders the output as an indented,
  tail-capped `[ran <command>]` context block and replies with an honest
  verdict parsed from pytest's own summary. Zero model calls end to end;
  one run round per turn; failures and unparseable output report honestly
- `need-run` shape: the script-only dispatch target for the requesting
  pass
- `run-verdict` shape: the deterministic pytest-summary parser the
  resumed turn dispatches to (pass/fail/error counts, FAILED lines,
  "no tests ran", could-not-execute, could-not-parse — all honest)
- Ladder battery turn 11 (the run rung): the delegated run executes
  client-side and the verdict must match the client's own result

### Fixed
- Catalog shapes are dispatch-resolvable again: dynamic dispatch resolves
  ensemble names non-recursively, so shapes living only under
  `ensembles/agentic-serving/` routed but silently failed at the seat
  (latent since v0.18.6 for `need-files`, invisible because its outcome
  rides the routing decision). Top-level copies restored; a regression
  test pins every `serves:`-declaring catalog shape to an identical
  top-level copy. Deeper single-home design question tracked as #106

## [0.18.7] - 2026-07-09

### Added
- Per-test isolation in the accept executor: each generated test function
  runs in its own subprocess with its own fresh sandbox, so module-global
  and filesystem state cannot leak across tests (the measured dominant
  false-reject class). Child cap and an aggregate wall budget are both
  surfaced in the report
- Bare-name-assert sanitizer: value-free `assert <name>` lines on names
  bound nowhere in the tests are stripped before execution (AST-grounded
  binding detection — loop/with/walrus/param bindings all count)
- Missing-import injection: whitelisted stdlib/pytest imports the
  test-writer omitted are prepended, excluding names the code binds; the
  shipped test artifact carries the sanitized+injected suite

### Changed
- classify routes "did/have you …" memory questions to explain
  deterministically (previously rode the stochastic decider)
- Recorded 10-turn ladder: 4/10 → 7/10 on the same seed

## [0.18.6] - 2026-07-09

### Added
- Client-file reads through the permission seam (issue #83, read half): a
  turn naming a file the serve can't see delegates a `read` tool_call to
  the client and resumes statelessly when the result comes back — the
  read renders as an `[read <path>]` context block, materializes into the
  accept-gate sandbox, and stays retrievable in later turns via the
  lossless selection. "Write tests for existing foo.py" now ships gated
  tests instead of rejecting on an invisible import
- `need-files` shape: the cheap script-only dispatch target for a turn
  that must first request client files (the reads request rides the
  routing decision, not the seat envelope)
- Tool-name resolution against the client's advertised tools for both
  read and write outcomes (hardcoded names survive as fallbacks)

### Changed
- One read round per turn: a failed or oversize read refuses honestly
  (`Refused: could not read <path>: <reason>`), never re-requests
- Read-result normalization locked to the captured OpenCode wire format
  (`<path>`/`<content>` tags, `N: ` line-number gutter, end-of-file
  trailer; bare `File not found:` failures); a structural `<content>`
  check outranks failure-prefix heuristics

## [0.18.5] - 2026-07-09

### Added
- The write-tests shape (issue #98): test-primary turns route via the new
  `tests-seat` intent to a dedicated shape — one test source, the
  deliverable executed against the materialized workspace alone, the
  executor-echoed tests shipped as the artifact. The shadowed-composite
  wrong accept (the gate validating a composite while the shipped test
  file carried a broken test) is structurally impossible
- Executor failure reports carry the failing source line, so retry rounds
  see which expectation disagreed with the workspace

### Changed
- test-writer seat prompt: bans bare assertRaises/assertRaisesRegex calls
  (unittest methods that NameError outside a class) and exception-message
  assertions (spec-free; the str(KeyError) quoting gotcha)

## [0.18.4] - 2026-07-09

### Added
- Judge-adequacy measurement harness (`benchmarks/judge_adequacy`): 16
  labeled fixtures through the real executor and judge seat, reporting
  false-reject / false-accept rates per class and per-fixture flip
  variance; run artifacts retained
- `adequacy-judge` as a standalone seat ensemble (the measurement subject;
  prompt lives in exactly one file)

### Changed
- The accept gate's adequacy signal is deterministic (`adequacy_check.py`,
  value-bearing-assert analysis) — measured model-judge FRR of 25–67% on
  adequate tests retired; FAR stays 0 by construction on value-free tests;
  one less model call per round (ADR-048 amended with the evidence)

### Fixed
- Async `test_*` functions execute instead of silently passing (a
  never-awaited coroutine counted as a pass — wrong-accept channel)
- The accept gate reads verdicts through sub-ensemble judge envelopes
- Adequacy checker review findings: loose try/except-pass no longer counts
  as value-bearing; `with assertRaises` / `pytest.raises` idioms count;
  test-unit collection matches the runner's TestCase dialect

## [0.18.3] - 2026-07-09

### Added
- TDD retry loop (issue #100): the accept-gate retry round holds round 1's
  tests fixed as the spec when they collected and were judged adequate, and
  regenerates only the code (`build-round` router + `build-code-round`,
  pure composition on the loop/dispatch primitives)
- `diagnostics.held_round` marks each round's mode in the build envelope;
  `LLM_ORC_SERVE_TRACE_SNIPPET` raises the turn-trace clip for live
  diagnosis

### Fixed
- The serve's own "Another round needed" status turns are filtered from
  the rendered conversation context (they accumulate on the append-only
  wire and fed generation seats as noise)
- Code extraction drops seat-emitted test fences, so deliverables no
  longer ship with the test suite embedded
- The test-writer seat prompt bans reflection-style tests
  (hasattr/callable), which fail correct implementations and pass wrong
  ones

## [0.18.2] - 2026-07-09

### Added
- Referent selection over the full wire history (issue #82, Stage 2 core):
  every conversation-written file's latest version is carried into the
  turn context, task-referenced files first under an independent cap
- `LLM_ORC_SERVE_WIRE_LOG=<path>`: per-request message-shape JSONL (roles,
  lengths, rolling prefix hashes; never content) for observing client-side
  history rewrites on the wire

### Fixed
- The accept-gate runner collects `unittest.TestCase` classes, not just
  `test_*` functions ("no test_* functions found" rejected good rounds)
- Selected write blocks are dropped whole under cap pressure instead of
  sliced mid-body, so gather never materializes a corrupted file
- A write sliced off the front of the tail render by the tail char cap is
  selected back into context instead of lost

## [0.18.1] - 2026-07-09

### Fixed
- Web UI reads the renamed `deliverable` result key (with a `synthesis`
  fallback for historical artifacts)
- Test-suite flake: per-test global-config isolation stops pytest-xdist
  workers racing on the real `~/.config/llm-orc`
- Validate-before-load covers loop bodies and literal dispatch targets;
  loop cycles reject at load instead of at the runtime depth limit
- Ensemble reference failures name the malformed referenced sibling
  instead of discrediting the valid root
- The accept gate and emit now share one fence extractor (three divergent
  copies could let the gate judge different code than shipped)
- An explicitly empty `system_prompt` suppresses the generic fallback again

### Changed
- Serving hot path: shared per-project caller, mtime-keyed serving-ensemble
  config cache, and turn-trace I/O off the event loop
- Shared `_helpers` module for the agentic-serving script nodes
- Tracked `agentic_serving:` config trimmed to the one consumed key;
  defaults for unenforced budget/autonomy keys no longer ship


## [0.18.0] - 2026-07-09

### Added
- Agentic serving: `llm-orc serve` exposes OpenAI-compatible endpoints
  (`/v1/models`, `/v1/chat/completions`) so agentic coding tools (OpenCode,
  Aider, Cline) can use composed ensembles as their model backend
- Declarative per-turn serving ensemble (classify, seat dispatch, marshal)
  with an accept-gated build pipeline: test-writer, code-writer, sandboxed
  executor, adequacy judge, and a bounded retry round
- Engine control-flow primitives: guard/branch (`when:`), bounded `loop:`,
  dynamic dispatch, `input_key` selection, and `input_scope: dependencies`
  verifier isolation
- Conversation memory: client-sent history threads into generation seats;
  conversation-written files materialize into the verification sandbox
- Topaz-keyed capability registry and shape catalog with validate-before-load
  admission; per-seat admission contracts via the validation framework
- Operator-private model profiles: gitignored `*.local.yaml` overrides load
  last deterministically, backing any tier with any provider
- Serving docs: `docs/serving.md`, `docs/serving-roadmap.md`,
  `docs/adrs/serving/`, and `docs/cli-reference.md`

### Changed
- README rewritten around the serving feature and condensed; the full CLI
  and configuration reference moved to `docs/cli-reference.md`
- `/v1/models` defaults to the local `agentic-tier-cheap-general` profile;
  hosted/paid seats are an operator opt-in
- Dependency updates clearing all pip-audit advisories (starlette 1.3.1,
  fastapi 0.139, cryptography 49, and others)

### Removed
- The bespoke imperative serving layer (`src/llm_orc/agentic/`, ~12.7K LOC),
  replaced by the declarative serving ensemble
- Spike-era ensembles, scripts, and profiles from the deployable config;
  the research corpus lives on the `research/agentic-serving-corpus` branch

### Fixed
- Multi-turn serving defects found via real-client batteries: latest-message
  selection, clean seat input, tool-result continuation, routing of
  interrogative turns, quote-wrapped client content, and eight pre-merge
  review findings (fail-closed routing, accept-gate boolean coercion,
  reference-resolution crash containment, loop-carry handling, and more)


## [0.17.0] - 2026-04-06

### Removed
- **Claude Pro/Max OAuth provider** — the `anthropic-claude-pro-max` provider, `OAuthClaudeModel`, `OAuthClaudeClient`, and `AnthropicOAuthFlow` have been removed following Anthropic's terms changes; all Anthropic access now uses the `anthropic-api` provider with API keys
- **Anthropic OAuth client module** — `oauth_client.py` deleted; generic OAuth infrastructure (used by Gemini) is preserved
- **Validation ensemble** — `validate-anthropic-claude-pro-max` template removed

### Changed
- **All model profiles** using `provider: anthropic-claude-pro-max` now use `provider: anthropic-api`
- **`test_token_refresh` command** simplified to display token status only (no longer attempts refresh via removed OAuth client)
- **`handle_anthropic_interactive_auth`** simplified to API key prompt only (no longer offers OAuth/both choices)

### Migration
- Users with `anthropic-claude-pro-max` credentials must reconfigure: `llm-orc auth add anthropic-api --api-key YOUR_KEY`
- Update any custom profiles or ensembles referencing `provider: anthropic-claude-pro-max` to `provider: anthropic-api`

## [0.16.0] - 2026-03-20

### Added
- **OpenAI-compatible provider** — new provider (`openai-compatible`) supports any server implementing the OpenAI `/v1/chat/completions` API (vLLM, LM Studio, OpenRouter, Ollama's `/v1`, etc.); profiles accept a `base_url` field to target specific endpoints; API key is optional for local endpoints
- **Endpoint probing for openai-compatible** — `get_provider_status` probes `GET {base_url}/models` at each unique endpoint found in openai-compatible profiles, returning available model lists; `check_ensemble_runnable` validates agent models against these lists and suggests alternatives
- **Typed provider status** — all provider status and ensemble runnability returns are now built from Pydantic models (`OllamaProviderStatus`, `CloudProviderStatus`, `OpenAICompatibleStatus`, `AgentRunnability`, `EnsembleRunnability`) with `.model_dump()` at the return boundary

## [0.15.11] - 2026-02-27

### Added
- **Ollama structured output (`ollama_format`)** — agent configs accept an `ollama_format` field (JSON schema dict or `"json"` string) that is passed to Ollama's constrained decoding via the `format` parameter; eliminates hallucinated output structure and suppresses Qwen3 thinking-token leaks on short inputs
- **Real Ollama token counts** — `OllamaModel` now reads `prompt_eval_count` and `eval_count` from Ollama responses instead of estimating via `len/4`; falls back to estimation when fields are absent
- **Real Ollama timing** — `duration_ms` now uses Ollama's `total_duration` instead of wall-clock time; detailed breakdown (`eval_duration_ns`, `prompt_eval_duration_ns`, `load_duration_ns`) included in per-agent usage metadata and artifacts

### Fixed
- **`--max-concurrent` now works** — the CLI flag and `concurrency.max_concurrent_agents` config value were plumbed through the system but never connected to execution; `AgentDispatcher` now uses an `asyncio.Semaphore` to enforce the limit, enabling sequential GPU scheduling for consumer hardware

## [0.15.10] - 2026-02-25

### Added
- **Ollama options pass-through** — profiles and agents can now specify an `options` dict with provider-specific parameters (`num_ctx`, `top_k`, `top_p`, `repeat_penalty`, `seed`, etc.) that are forwarded to the Ollama API; profile and agent options are deep-merged with agent keys winning on conflict; explicit `temperature` and `max_tokens` fields always take precedence

## [0.15.9] - 2026-02-25

### Fixed
- **Profile registry unification** — `ConfigurationManager.get_model_profiles()` now scans individual YAML files in `profiles/` directories, matching what `ProfileHandler` already found; profiles created via `create_profile` are now visible at runtime
- **Silent ensemble swallowing** — `EnsembleLoader` now logs warnings for invalid ensemble YAML instead of silently skipping them
- **timeout_seconds on all agent types** — moved `timeout_seconds` from `LlmAgentConfig` to `BaseAgentConfig` so script and ensemble agents accept it (previously rejected by `extra="forbid"`)
- **Newline mangling in script agent input** — added `INPUT_TEXT` env var that preserves real newlines for text-processing scripts; `INPUT_DATA` retains the full JSON contract for schema-aware scripts

### Added
- **`--input-file` / `-f` for invoke** — CLI and MCP invoke now accept a file path whose contents become the input data; priority: positional > option > file > stdin > default

## [0.15.8] - 2026-02-24

### Refactored
- **Execution sub-packages (U3)** — reorganized flat `core/execution/` (32 files) into 5 sub-packages: `fan_out/`, `scripting/`, `runners/`, `phases/`, `monitoring/`; 21 files moved, ~170 import statements rewritten, zero cross-sub-package imports
- **OrchestraService as composition root (M1)** — CLI commands now route through `OrchestraService` instead of constructing handlers directly; both MCP and CLI share the same application service
- **ExecutorFactory required collaborators (M2)** — `EnsembleExecutor` construction pushed into factory; child executors share immutable infrastructure while isolating mutable state
- **Narrow exception handling (M4)** — replaced broad `except Exception` clauses with specific exception types across execution pipeline
- **HTTPConnectionPool.configure() (M6)** — classmethod replaces module-level mutation for connection pool configuration
- **TemplateProvider protocol (E3)** — `ConfigurationManager` now receives an injected `TemplateProvider` instead of importing template logic directly
- **ConfigurationManager split (E2/U1)** — separated construction from provision; lighter initialization path
- **Handler relocation (E1)** — moved handler files from `mcp/handlers/` to `services/handlers/`
- **set_project concurrency (E8)** — added `asyncio.Lock` to prevent concurrent `handle_set_project` calls
- **Typed agent configs (U5)** — replaced `_current_agent_configs` temporary field with typed dataclass
- **CLI test routing (U15)** — remaining CLI tests now exercise `OrchestraService` instead of bypassing it

### Removed
- **Typed event system (M3)** — deleted unused Pydantic event hierarchy (`core/events/`)
- **Completed audit documentation** — removed `codebase-audit.md` and remediation plan (all 36 findings resolved)

### Fixed
- **Intermittent test failures** — resolved timing-sensitive tests and suppressed spurious warnings
- **`invoke_streaming` wiring (E4)** — connected streaming invocation to real execution engine

### Tests
- Reduced assertion roulette (U10): removed 3 redundant `assert X is not None` tests that duplicated DI contract test
- Removed eager test (U11): deleted `test_caching.py` with inline `ResultCache` class that had no production counterpart
- Added BDD feature files (U12) for ADRs 010–014

### Docs
- Updated `architecture.md`, `script-agent-architecture.md`, and ADRs 002, 006, 007 to reflect execution sub-package paths

## [0.15.7] - 2026-02-22

### Fixed
- **Profile validation in web UI** — `ProfileHandler.get_all_profiles()` now seeds from `ConfigurationManager.get_model_profiles()` before scanning `profiles/` directories; profiles defined only in `config.yaml` (e.g. `validate-ollama`) were previously invisible to the UI and treated as unvalidated
- **Spurious `RuntimeError` on plain-text agent output** — `AgentRequestProcessor.process_script_output_with_requests()` now returns gracefully with empty `agent_requests` when the response is not JSON; callers also guard the call to script agents only, preventing the error from appearing for LLM agent responses
- **Ensemble runs reported as "Failed" in web UI** — `ExecutionHandler.invoke()` now maps internal status `"completed"` → `"success"` and `"completed_with_errors"` → `"error"` at the API boundary; the frontend was receiving `"completed"` and treating it as failure

## [0.15.6] - 2026-02-22

### Refactored
- **ProjectContext value object** — frozen dataclass groups `project_path` and `ConfigurationManager` for atomic handler propagation on `set_project`
- **OrchestraService extraction** — shared application service replaces MCPServer as the composition root; both MCP and web ports are now thin protocol adapters
- **Typed result models** — `AgentResult`, `ExecutionMetadata`, and `ExecutionResult` dataclasses replace `dict[str, Any]` in the execution pipeline
- **ExecutorFactory** — centralizes `EnsembleExecutor` construction; child executors share immutable infrastructure while isolating mutable state

### Docs
- Removed completed `codebase-audit.md` (all 8 stewardship items and 18 findings resolved)
- Updated `architecture.md`, `coding-standards.md`, and ADRs 003, 004, 009, 010 to reflect structural changes

## [0.15.5] - 2026-02-21

### Fixed
- **`set_project` config propagation gaps** — `_execution_handler` and `_promotion_handler` now receive the updated `ConfigurationManager` when `set_project` is called; previously both held a stale pre-`set_project` reference

### Refactored
- **Dead code deletion** — removed the `communication/protocol.py` cluster (`Message`, `ConversationManager`, `MessageProtocol`) and the `contracts/`+`reference/` packages (`ScriptContract`, `ContractValidator`, `FileWriteScript`, `JsonExtractScript`) — 5,323 lines across 20 files; no production code referenced these clusters

### Tests
- Reduced assertion roulette in ensemble execution tests: split two multi-concern fallback tests into focused pairs and added diagnostic messages to 20 assertions
- Added route-level unit tests for `web/api/scripts`, `web/api/artifacts`, and `web/api/profiles` update endpoint; coverage restored to 90.3%

## [0.15.4] - 2026-02-21

### Fixed
- **Library browse/search silent failures** — `_browse_ensembles` and `_search_ensembles` now log at DEBUG with full traceback when a YAML file fails to parse, rather than silently skipping it
- **Library scripts browse depth** — `library_browse`, `library_search`, and `library_info` now recurse fully into nested script directories (e.g. `scripts/specialized/network-science/`) instead of stopping one level short; category is the immediate parent directory name
- **README `library_copy` example** — source path corrected from `"code-analysis/security-review"` to `"ensembles/code-analysis/security-review"` (path is relative to library root)
- **`asyncio.get_event_loop()` deprecation** — replaced with `get_running_loop()` in `OAuthClaudeModel` and `ClaudeCLIModel`

### Changed
- **`OAuthClaudeModel.SUPPORTS_CUSTOM_ROLE_PROMPT = False`** — class-level attribute surfaces the Liskov-breaking behaviour; `ModelInterface` base now declares `SUPPORTS_CUSTOM_ROLE_PROMPT: bool = True` as the default; a `WARNING` is logged when a custom role is injected via conversation turn
- **README: MCP library tools** — added note that tools are local-filesystem-only and require `LLM_ORC_LIBRARY_PATH` for Homebrew/pip installs; added Contributing to the Library section

## [0.15.3] - 2026-02-21

### Fixed
- **`eval()` sandbox security** — execution context now passed as `locals` argument rather than merged into `restricted_globals`; prevents LLM-produced context keys (e.g. `__builtins__`, `len`) from shadowing or escaping the sandbox
- **Version fossil** — `__version__` now resolved at runtime via `importlib.metadata.version("llm-orchestra")` instead of the stale hard-coded string `"0.3.0"`
- **Silent agent erasure** — `asyncio.gather` exceptions in parallel phase execution now produce a synthetic `status: "failed"` record instead of silently dropping the agent from results
- **Silent failures logged** — seven previously silent `except Exception: pass` sites (streaming merger, artifact saving, agent request processing, model fallback loading, progress-controller UI calls) now log at `WARNING` or `DEBUG` with full traceback context
- **Deprecated `asyncio.get_event_loop()`** — replaced with `get_running_loop()` in `OAuthClaudeModel` and `ClaudeCLIModel`; `get_event_loop()` is deprecated in Python 3.10+ and unnecessary inside async context

### Changed
- **`AgentExecutor` renamed to `AgentResourceMonitor`** — class name and file now reflect actual responsibility (resource monitoring and metrics); execution lives in `LlmAgentRunner` / `ScriptAgentRunner`
- **`OAuthClaudeModel.SUPPORTS_CUSTOM_ROLE_PROMPT = False`** — class-level attribute surfaces the Liskov-breaking behaviour; `ModelInterface` base now declares `SUPPORTS_CUSTOM_ROLE_PROMPT: bool = True` as the default; a `WARNING` is logged when a custom role is injected via conversation turn
- **BDD contracts test** — `test_adr_003_testable_contracts.py` now imports `ScriptContract`, `ScriptMetadata`, `TestCase`, `ScriptCapability`, `ScriptDependency` from `llm_orc.contracts` instead of defining local shadow classes
- **Documentation corrected** — `architecture.md` marks WebSocket/batch/registration system as not yet implemented; `coding-standards.md` coverage threshold aligned to 90% (matching `pyproject.toml`); ADR-010 status changed from Proposed to Implemented

### Removed
- **Dead code constellation** — deleted orphaned Pydantic event hierarchy (`core/events/base.py`, `script_interaction.py`, `script_schemas.py`), hollow `testing/contract_validator.py` stub and CLI wrapper, and five associated test files

### Security
- Added `TestEvalSandboxSecurity` test class with five adversarial tests: `__builtins__` key injection, `__import__` unavailability, builtin shadowing via context keys, and a passing legitimate-context test

## [0.15.2] - 2026-02-21

### Fixed
- **MCP `set_project` handler propagation** — `create_ensemble`, `validate_ensemble`, and `check_ensemble_runnable` now correctly use the project directory after `set_project` is called; previously all handlers held a stale reference to the pre-`set_project` `ConfigurationManager`
- **`validate_ensemble` profile resolution** — profiles stored as individual YAML files in the profiles directories are now found by validation; previously only profiles declared under `model_profiles:` in a `config.yaml` were recognized

### Refactored
- Reduced cognitive complexity in `PromotionHandler._get_profile_tier` and `list_dependencies` (extracted `_profile_in_dir`, `_build_agent_dep_info`, `_collect_dep_sets`)
- Reduced cognitive complexity in `DependencyResolver.enhance_input_with_dependencies` (extracted `_compute_agent_input`)

## [0.15.1] - 2026-02-20

### Added
- **Ensemble Promotion Tools** — 4 new MCP tools for managing ensembles across tiers
  - `promote_ensemble` — copy ensemble + profile dependencies from local to global or library tier (with dry-run, overwrite, include_profiles options)
  - `list_dependencies` — inspect all profiles, models, and providers an ensemble requires
  - `check_promotion_readiness` — assess whether an ensemble can be promoted and what's missing
  - `demote_ensemble` — remove an ensemble from a higher tier with optional orphaned profile cleanup

### Fixed
- **Ollama detection in MCP subprocess** — `get_provider_status` now reports the actual error instead of silently returning "Ollama not running" when the check fails in the MCP server subprocess context
- **Ollama host fallback** — added `OLLAMA_HOST` env var support and automatic localhost→127.0.0.1 fallback for environments where DNS resolution differs

## [0.15.0] - 2026-02-20

### Added
- **Composable Ensemble Orchestration** — ensembles can now reference other ensembles, select specific keys from upstream output, and compose with fan-out for routing patterns
- **Ensemble Agent Type (ADR-013)** — agents can reference another ensemble via `ensemble: child-name`
  - Child ensembles execute recursively with shared infrastructure (config, credentials, models)
  - Mutable state (usage, events, streaming) is isolated per child execution
  - Configurable depth limit prevents unbounded nesting (default: 5)
  - Cross-ensemble cycle detection at load time via DFS on reference graph
  - Child executors suppress artifact saving to avoid duplicate persistence
- **Input Key Routing (ADR-014)** — agents can select a specific key from upstream JSON output via `input_key: key_name`
  - `DependencyResolver` selects `output[input_key]` from the first upstream dependency
  - Missing key or non-dict upstream produces a runtime error (per Invariant 14)
  - Composes with fan-out: `input_key` selects the array, `fan_out` expands per item
  - Works with all agent types (LLM, script, ensemble)
- **Pydantic Agent Configs (ADR-012)** — typed, validated agent configuration models
  - `LlmAgentConfig`, `ScriptAgentConfig`, `EnsembleAgentConfig` with discriminated union
  - `extra="forbid"` catches typos and invalid fields at parse time
  - `parse_agent_config()` factory discriminates by key presence (`script`, `ensemble`, `model_profile`)
  - Replaces `dict[str, Any]` throughout the execution pipeline
- **Routing Demo Ensemble** — example ensemble demonstrating the classify → route → fan-out → synthesize pattern

### Changed
- Removed conversational ensemble dead code (ADR-011): `ConversationalEnsembleManager`, `ConversationalDependencyResolver`, `ConversationalConfig`, and related modules
- Agent type routing in `EnsembleExecutor._execute_agent` now uses `isinstance` dispatch on Pydantic models instead of dict key inspection

## [0.14.4] - 2026-02-19

### Added
- Model profiles and agent configs now support `temperature` and `max_tokens` generation parameters
  - Profile YAML sets defaults; agent config in ensemble YAML can override per-agent
  - Supported across all providers: Ollama, Anthropic, Google Gemini
  - MCP `create_profile` tool accepts the new parameters

### Changed
- Merged `EnhancedScriptAgent` into `ScriptAgent`, removing the re-export shim
- Dissolved `AuthCommands`, `ConfigCommands`, and `ResultsProcessor` classes into plain module-level functions
- Extracted `FanOutCoordinator`, `PhaseMonitor`, `PhaseResultProcessor`, `AgentDispatcher` from `EnsembleExecutor`
- Extracted `EnsembleCrudHandler`, `ExecutionHandler`, `ResourceHandler` from `MCPServer`
- Unified `execute()` and `execute_with_user_input()` into `_execute_core`
- Promoted `_run_validation` and `_classify_failure_type` to module-level functions
- Removed 9 delegation stubs from `EnsembleExecutor`
- Removed dead code: `RoleManager`, `ModelManager`, `ConversationalDependencyResolver`, visualization subsystem, and other unused modules
- Removed duplicate `calculate_usage_summary` from `UsageCollector`
- Marked 3 self-free methods as `@staticmethod` in dependency resolver/analyzer
- Eliminated 11 thin delegation wrappers from `MCPServer`
- Consolidated shared helpers across MCP and web API modules

### Fixed
- Use bare `raise` instead of `raise e` in anthropic.py
- Pass `model_name` to `ClaudeModel` in `_create_api_key_model`

## [0.14.3] - 2026-02-18

### Changed
- Removed dead code: `RoleManager`, `ModelManager`, `provider_utils`, `visualization/integration`, unused methods from `cli_utils`, `agent_request_processor`, `artifact_manager`, `visualization/stream`
- Consolidated `get_mcp_server()` singleton across web API modules
- Consolidated `_get_agent_attr()` helper across MCP handler modules
- Extracted `_find_profile_file()` in profile handler to remove duplication
- Deleted 30 pass-only BDD scenarios with no test value
- Moved 5 integration tests from `tests/unit/` to `tests/integration/`
- Added shared `TestClient` fixture for web API tests
- Added `.complexipy_cache/` to `.gitignore`

## [0.14.2] - 2026-02-16

### Added
- Python 3.13 support (tested in CI on Ubuntu and macOS)
- Pinned pydantic>=2.12 for forward compatibility

### Changed
- README license text updated to AGPL-3.0

## [0.14.1] - 2026-02-16

### Fixed
- `create_ensemble` from template now preserves all agent fields (`type`, `script`, `parameters`, `cache`, `fan_out`) instead of only `name`, `model_profile`, and `depends_on`
- `validate_ensemble` now detects script agents by the `script` field, not just explicit `type: script`
- Script paths resolve relative to project directory (from `set_project`) instead of working directory, fixing MCP server usage from consuming projects
- Plexus ensemble uses relative script paths instead of absolute paths

### Added
- `llm_orc.script_utils` module with shared `unwrap_input()` for script envelope handling
  - Handles ScriptAgentInput, legacy wrapper, and direct input formats
  - Reads `AGENT_PARAMETERS` env var as fallback for parameters
  - Optional `debug=True` mode logs envelope diagnostics to stderr
- Fan-out feature documented in README and architecture docs

## [0.14.0] - 2026-02-12

### Changed
- **License changed from MIT to AGPL-3.0-or-later**
- Replaced Tailwind CSS with Pico CSS for web UI
- Collapsible sections for ensemble source and directory groups in web UI

### Added
- Runnable check endpoint and relative_path field for ensembles

### Security
- Upgraded all dependencies to fix 14 known vulnerabilities
  - aiohttp 3.12.14 → 3.13.3 (GHSA-6mq8-rvhq-8wgg)
  - cryptography 45.0.5 → 46.0.5
  - urllib3 2.6.2 → 2.6.3 (GHSA-38jv-5279-wg99)
  - python-multipart 0.0.20 → 0.0.22 (GHSA-wp53-j4wj-2cfg)
  - filelock 3.20.1 → 3.20.3, pip 25.3 → 26.0, pyasn1 0.6.1 → 0.6.2

### Fixed
- Reduced cognitive complexity in 9 functions to pass stricter linter thresholds
- Migrated `str, Enum` to `StrEnum` for ruff 0.15 compatibility
- Fixed mypy 1.19 type annotation issue in contract validator

## [0.13.0] - 2025-12-19

### Added
- **Web UI for Ensemble Management (ADR-010, Issue #74)**
  - Local web interface at `llm-orc web [--port 8765] [--host 127.0.0.1] [--open]`
  - FastAPI server with REST API endpoints for ensembles, profiles, scripts, and artifacts
  - Vite + Preact frontend with Tailwind CSS dark theme
  - Slide-out panel design for detail views and forms
  - Profile CRUD with modal forms
  - Script browser with category grouping and test runner
  - Artifact viewer with execution metrics and results
  - Eddi-lab purple gradient theme with tab navigation

- **Fan-Out Agent Pattern (Issue #73)** - Map-reduce style parallel chunk processing
  - Agents with `fan_out: true` automatically expand into N parallel instances
  - Detects JSON arrays and `{"data": [...]}` script outputs from upstream agents
  - Instance naming: `processor[0]`, `processor[1]`, `processor[2]`, etc.
  - Results gathered under original agent name with per-instance status tracking
  - Partial success support: continues with available results on instance failures
  - Config validation: `fan_out: true` requires `depends_on` field

- **Fan-Out Modules**
  - `FanOutExpander` - Detects arrays and expands agents into indexed instances
  - `FanOutGatherer` - Collects and orders instance results with status tracking

- **Fan-Out Integration Points**
  - Phase execution with automatic fan-out detection and expansion
  - Chunk-indexed input preparation in DependencyResolver
  - Instance name normalization in DependencyAnalyzer
  - Fan-out stats aggregation in ResultsProcessor
  - Artifact markdown reports with fan-out execution summaries

- **Test Ensemble**
  - `fan-out-test` ensemble with chunker + processor scripts for validation

### Security
- Upgraded filelock 3.18.0 → 3.20.1 (GHSA-w853-jp5j-5j7f TOCTOU race condition)
- Upgraded urllib3 2.5.0 → 2.6.2 (GHSA-gm62-xv2j-4w53, GHSA-2xpw-w6gg-jr37)

## [0.12.3] - 2025-12-04

### Fixed
- Script agents now receive upstream dependency results via JSON stdin
  - DependencyResolver builds proper ScriptAgentInput JSON for script agents
  - Inline scripts receive dependencies via stdin (not just environment variables)
  - File-based scripts receive dependencies via both stdin and environment variables
  - Fixes mixed script→LLM→script dependency chains in ensembles

## [0.12.2] - 2025-12-04

### Fixed
- MCP server graceful shutdown on Ctrl+C (no more threading exceptions)
- Clearer MCP server output: minimal for stdio, detailed for HTTP transport

### Changed
- HTTP transport now shows endpoint URLs for web UI integration
- Reduced Homebrew package size from 99MB to ~58MB

## [0.12.1] - 2025-12-04

### Added
- `set_project` MCP tool for multi-project support
  - Allows MCP server to operate on any project directory
  - ConfigurationManager accepts optional `project_dir` parameter
  - All subsequent tool calls use the specified project's config
  - Updated `get_help` with `context_management` category

## [0.12.0] - 2025-12-04

### Added
- **MCP Server Architecture (ADR-009)** - Model Context Protocol server for MCP client integration
  - **25 MCP tools** organized by category: core execution, provider discovery, CRUD operations
  - **FastMCP SDK integration** with decorator-based tool and resource registration
  - **Streaming progress** via FastMCP Context for real-time execution feedback
  - **Automatic artifact storage** with JSON and Markdown output for each execution

- **Core Execution Tools**
  - `invoke` - Execute ensembles with streaming progress and artifact storage
  - `list_ensembles` - List all ensembles from local/library/global sources
  - `validate_ensemble` - Validate configuration, profiles, and dependencies
  - `update_ensemble` - Modify ensemble config with dry-run and backup support
  - `analyze_execution` - Analyze execution artifact data

- **Provider Discovery**
  - `get_provider_status` - Show available providers and Ollama models
  - `check_ensemble_runnable` - Validate ensemble can run, suggest local alternatives

- **CRUD Operations**
  - Ensemble: `create_ensemble`, `delete_ensemble`
  - Profile: `list_profiles`, `create_profile`, `update_profile`, `delete_profile`
  - Script: `list_scripts`, `get_script`, `test_script`, `create_script`, `delete_script`
  - Library: `library_browse`, `library_search`, `library_copy`, `library_info`
  - Artifact: `delete_artifact`, `cleanup_artifacts`

- **Agent Onboarding**
  - `get_help` - Comprehensive documentation for agents using the MCP server
  - Directory structure, YAML schemas, tool categories, and workflow patterns

- **MCP Resources** (read-only data access)
  - `llm-orc://ensembles` - List all available ensembles
  - `llm-orc://ensemble/{name}` - Get complete ensemble configuration
  - `llm-orc://profiles` - List available model profiles
  - `llm-orc://artifacts/{ensemble}` - List execution artifacts
  - `llm-orc://artifact/{ensemble}/{id}` - Get individual artifact details
  - `llm-orc://metrics/{ensemble}` - Get aggregated execution metrics

- **CLI Integration**
  - `llm-orc mcp serve` - Start MCP server for MCP clients
  - HTTP transport option for debugging

### Technical
- 64 BDD scenarios validating MCP server behavior
- 118 unit tests for MCP server components
- Dependency injection for testability
- Test injection points for mocking Ollama status

## [0.11.0] - 2025-11-25

### Added
- **[#24] Script Agent System** - Complete infrastructure for script-based agents in ensembles
  - **EnhancedScriptAgent**: JSON stdin/stdout contract with Pydantic schema validation
  - **ScriptResolver**: Priority-based script discovery from `.llm-orc/scripts/` directories
  - **ArtifactManager**: Timestamped execution results with JSON and Markdown output
  - **Implicit agent type detection**: Auto-detect script vs LLM agents by configuration fields
  - **Human-in-the-loop workflows**: Interactive user input primitives for research validation
  - **CLI commands**: `scripts list`, `scripts show`, `scripts test` for script management
  - **Library integration**: Automatic primitive script installation from llm-orchestra-library

- **Primitive Script Library** - Ready-to-use scripts for common operations
  - `file-ops/`: read_file.py, write_file.py for file I/O
  - `user-interaction/`: get_user_input.py, confirm_action.py for interactive workflows
  - `data-transform/`: json_extract.py for data manipulation
  - `control-flow/`: replicate_n_times.py for execution control

- **Pydantic Schema System** - Type-safe interfaces for script agents
  - `ScriptAgentInput/Output` schemas for contract validation
  - `ConversationState` for multi-turn conversation tracking
  - Event-driven architecture foundation with base Event model

- **BDD Test Suite** - 164 behavioral scenarios validating all ADRs
  - ADR-001: Pydantic script interfaces
  - ADR-002: Composable primitive system
  - ADR-003: Testable script contracts
  - ADR-005: Multi-turn conversations
  - ADR-006: Library-based primitives architecture
  - ADR-007: Progressive ensemble validation
  - ADR-008: LLM-friendly CLI and MCP design

### Changed
- **Library source configuration**: Require explicit `LLM_ORC_LIBRARY_SOURCE` for remote fetching
- **Init behavior**: Graceful fallback when no library is configured (no scripts installed by default)
- **Configuration hierarchy**: `with_scripts` parameter propagated through init chain

### Technical
- 142 commits implementing Issue #24 requirements
- 2,331 tests passing with 93.5% coverage
- Full compliance with ruff, mypy strict, and complexipy standards
- Security controls for script execution with command validation

## [0.10.1] - 2025-08-07

### Fixed
- **Critical Dependency**: Added missing `psutil>=5.9.0` dependency required for adaptive resource management
  - Resolves `ModuleNotFoundError: No module named 'psutil'` when using resource monitoring features
  - Ensures Homebrew formula includes all required dependencies for v0.10.0 features

## [0.10.0] - 2025-08-07

### Added
- **🎯 Adaptive Resource Management** - Complete system for monitoring and managing agent execution resources
  - Semaphore-based concurrency control with configurable `max_concurrent` limits
  - Real-time CPU and memory monitoring during ensemble execution
  - Per-phase performance metrics with peak and average resource tracking
  - User guidance and optimization recommendations based on system performance
  - AgentExecutor integration with comprehensive resource monitoring hooks
  - Backward compatible with existing ensemble configurations
- **🏗️ JSON-First Rendering Architecture** - Unified data transformation and presentation system
  - Schema-driven transformation from raw execution data to structured JSON
  - Consistent text/markdown renderers with single source of truth
  - API-ready structured output for all execution data
  - Eliminated scattered formatting functions across visualization modules
  - Comprehensive data schemas for execution results, metrics, and usage data
- **📊 Enhanced Monitoring & Visualization** - Improved execution feedback and display
  - Per-phase performance statistics with detailed resource breakdowns
  - Peak and average CPU/memory utilization tracking across execution phases
  - Final dependency graph display showing agent relationships after completion
  - User-friendly 1-based phase numbering for better readability
  - Model profile and actual model display in agent execution results
- **⚡ Parallel Execution Improvements** - Enhanced concurrent agent processing
  - Async parallel execution for independent agent phases
  - Improved performance monitoring for parallel workloads
  - Better dependency-aware scheduling and resource allocation
- **🔄 Enhanced Fallback Model System** - Improved model reliability and flexibility
  - Configurable fallback model chains for better resilience
  - Clear fallback status display in execution results
  - Enhanced error handling and recovery mechanisms

### Technical
- **Modular Architecture** - Broke down monolithic visualization.py into focused components
  - `visualization/dependency.py` - Agent dependency graph logic
  - `visualization/performance_metrics.py` - Resource and performance formatting
  - `visualization/results_display.py` - Execution results presentation
  - `visualization/streaming.py` - Real-time execution display and progress tracking
- **Code Quality** - Function complexity reduction and comprehensive testing
  - Extracted helper functions to reduce cyclomatic complexity violations
  - 95.19% test coverage with 1544+ passing tests
  - MyPy strict type checking compliance across all modules
  - Ruff formatting and linting compliance
- **Performance** - Optimized resource monitoring and execution coordination
  - Minimal overhead resource monitoring during execution
  - Efficient per-phase metrics collection and aggregation
  - Streamlined JSON-first architecture reducing rendering complexity

### Fixed
- Timing test reliability in CI environments with appropriate overhead allowances
- Phase numbering consistency across all output formats (now 1-based)
- Memory and CPU metric calculation accuracy using phase-based data
- Test coverage gaps in visualization and execution modules

## [0.9.1] - 2025-07-26

### Added
- **Dynamic Template Fetching** - Configuration templates now fetched dynamically from LLM Orchestra Library
  - Templates moved from local package to centralized library repository
  - Automatic fetching during `llm-orc init` and global config setup
  - Graceful fallback to local templates when library unavailable
  - Templates include: `global-config.yaml`, `local-config.yaml`, `example-local-ensemble.yaml`
  - Validation ensemble templates for testing authentication
- **Template Library Integration** - Added comprehensive template management to library repository
  - Templates available at: `https://raw.githubusercontent.com/mrilikecoding/llm-orchestra-library/main/templates/`
  - Follows same dynamic fetching pattern as ensemble commands
  - Enhanced configuration system with centralized template management

### Technical
- Enhanced `ConfigurationManager` with dynamic template content fetching
- Added `get_template_content()` function in library module with error handling
- Comprehensive test coverage for template fetching and fallback mechanisms
- Integration tests for configuration manager template usage
- Templates can be updated independently from main package releases

## [0.9.0] - 2025-07-26

### Added
- **Library CLI Commands** - Complete system for browsing and managing ensembles from the LLM Orchestra Library
  - `llm-orc library categories` - List all available ensemble categories with descriptions
  - `llm-orc library browse <category>` - Browse ensembles within a specific category
  - `llm-orc library show <ensemble>` - Display comprehensive ensemble metadata including model profiles, agent details, dependencies, and execution flow
  - `llm-orc library copy <ensemble>` - Copy ensembles from GitHub to local or global configuration with conflict handling
  - Library commands integrated into help system with 'l' alias shortcut
  - Comprehensive tab completion for category names and ensemble paths
  - Rich emoji-based UI for better user experience
  - Graceful error handling for network requests and invalid YAML
- **Enhanced Documentation** - Updated README.md with library CLI commands usage examples

### Technical
- Added `cli_library/` module with complete library management functionality
- Extended `cli_completion.py` with library ensemble path completion
- Comprehensive test coverage for all library commands (15 tests)
- Full integration with existing configuration system
- TDD implementation following project standards

## [0.8.1] - 2025-07-25

### Added
- **Tab Completion Support** - Comprehensive shell completion for improved CLI usability
  - Ensemble name completion for `invoke` and `serve` commands
  - Provider name completion for all authentication commands (`auth add`, `auth remove`, etc.)
  - Built-in `llm-orc completion` command with shell-specific setup instructions
  - Support for bash, zsh, and fish shells
  - Dynamic completion that loads data at completion time
  - Graceful error handling to prevent shell completion failures

### Technical
- Added `cli_completion.py` module with Click-based completion functions
- Comprehensive test coverage for completion functionality (7 tests, 82% coverage)
- Full type safety compliance with strict mypy checking
- TDD implementation following project standards

## [0.8.0] - 2025-07-25

### Added
- **Comprehensive Code Architecture Refactoring** - Major structural improvements for maintainability and scalability
  - Systematic file restructuring from large monolithic files to focused modules
  - New core/ directory structure for authentication, config, execution, and models
  - CLI commands organized into dedicated modules with clear separation of concerns
  - Agent types now have dedicated modules (script_agent moved to agents/)
  - Provider-specific implementations separated into individual model modules
- **Static Analysis Integration** - Enhanced code quality with automated security and dead code detection
  - Bandit security vulnerability scanning integrated into make lint pipeline
  - Vulture dead code detection for cleaner codebase maintenance
  - Individual analysis commands: `make security`, `make dead-code`
  - Complexipy complexity analysis with configurable thresholds
- **Test Quality Improvements** - Dramatically improved test reliability and coverage
  - Test warnings reduced from 22 to 4 (82% improvement)
  - Fixed AsyncMock contamination issues with better mocking strategies
  - Test coverage improved from 83% to 96%
  - Test organization now mirrors src directory structure for better navigation
- **Security Enhancements** - Critical security improvements for script execution
  - Fixed HIGH severity security issue in script_agent.py subprocess execution
  - Replaced dangerous shell=True with safer shlex.split() argument parsing
  - Added comprehensive command validation with dangerous command blocking
  - Enhanced error handling and timeout management for script agents

### Changed
- **Module Organization** - Complete restructuring of codebase architecture
  - `ensemble_execution.py` → Multiple focused execution modules in core/execution/
  - `authentication.py` → Separate core/auth/ with dedicated OAuth flows
  - `models.py` → Individual provider modules (anthropic.py, google.py, ollama.py)
  - CLI commands → Organized command modules in cli_modules/
  - Tests → Restructured to mirror src organization for better maintainability
- **Developer Experience** - Enhanced development workflow and tooling
  - `make lint` now includes 5 quality tools: mypy, ruff, complexipy, bandit, vulture
  - Pre-commit pipeline enhanced with security and dead code analysis
  - Better error messages and command validation
  - Improved test isolation and reliability

### Fixed
- Performance test timing issues in CI environments with adjusted thresholds
- Flaky tests due to AsyncMock contamination and timing sensitivities
- Security vulnerabilities in script execution with subprocess calls
- Dead code and unused imports across the codebase
- Complex function decomposition for better maintainability

### Technical Details
- 46 commits of systematic refactoring work
- 30,614 additions, 5,626 deletions
- All 1,261 tests passing with enhanced reliability
- Complexity reduction in multiple functions from 15+ to <10
- Enhanced make targets for development workflow

## [0.7.0] - 2025-07-19

### Added
- **Comprehensive CLI Visualization System** - Transform ensemble execution from black box to transparent process
  - Real-time progress tracking with Rich console streaming and live status updates
  - Professional dependency tree visualization showing execution hierarchy and flow
  - Rich symbols and colors for agent status (✓ completed, ◐ running, ✗ failed, ○ pending)
  - Markdown rendering for agent responses with automatic code block detection
  - Performance metrics display including duration, token usage, cost breakdown, and per-agent statistics
  - Cross-terminal compatibility with proper width detection and text wrapping
  - Streaming execution with live dependency tree updates during processing
  - Detailed vs simplified output modes for different use cases
- **CLI Module Refactoring** - Improved maintainability and extensibility
  - Extracted CLI code into focused modules (auth, commands, config, visualization)
  - Enhanced command organization and help display
  - Better separation of concerns for future CLI enhancements

### Fixed
- **Text Overflow Issues** - Resolved content getting cut off in various terminal environments
  - Native Rich text wrapping with proper terminal width detection
  - Consistent display across different terminal applications and sizes
  - Word boundary preservation preventing mid-word line breaks
  - Background color overflow fixes for markdown content

### Changed
- **Rich Library Integration** - Upgraded to professional terminal output
  - Replaced basic text output with Rich console formatting
  - Enhanced visual feedback for better user experience
  - Professional styling consistent with modern CLI tools

## [0.6.0] - 2025-07-17

### Added
- **Agent Dependencies** - New flexible dependency system using `depends_on` field
  - Agents can depend on specific other agents for sophisticated orchestration patterns
  - Automatic dependency validation with circular dependency detection using DFS
  - Missing dependency validation prevents configuration errors
  - Parallel execution of independent agents with sequential execution after dependencies
- **Streaming by Default** - Enhanced real-time user experience
  - Streaming enabled by default in performance configuration
  - CLI shows effective streaming setting from config
  - Real-time progress updates during ensemble execution
- **Enhanced Configuration System** - Better model profile management
  - Migration to `anthropic-claude-pro-max` with correct pricing (cost: 0.0)
  - Performance configuration section with streaming and concurrency settings
  - Improved CLI configuration display and validation

### Changed
- **BREAKING: Ensemble Configuration Format** - Migration required for existing ensembles
  - Replaced `coordinator` pattern with `depends_on` agent dependencies
  - Coordinator field removed from EnsembleConfig dataclass
  - All ensemble templates updated to use new dependency pattern
  - Legacy coordinator-based ensembles need manual migration
- **Architecture Enhancement** - Improved maintainability and performance
  - Removed centralized synthesis bottleneck for better performance
  - EnsembleExecutor handles dependency graphs instead of coordinator logic
  - Synthesis now handled by dependent agents rather than separate coordinator
- **Documentation Cleanup** - Consolidated essential information
  - Removed outdated documentation files (agent_orchestration.md, pr_review_ensemble.md, etc.)
  - Updated README with new dependency-based configuration examples
  - Added agent dependencies section with benefits and usage patterns
  - Kept only essential docs: design_philosophy.md and research analysis

### Fixed
- **Dependency Validation** - Robust configuration error prevention
  - Comprehensive circular dependency detection at configuration load time
  - Missing dependency validation with clear error messages
  - All ensemble files validated for dependency correctness
- **Test Coverage** - Complete migration to new architecture
  - Updated all 209 tests to use new dependency pattern
  - Removed coordinator-specific test files
  - Added dependency validation tests for edge cases
  - Performance tests updated to use `depends_on` instead of `dependencies`

### Performance
- **Parallel Execution** - Better resource utilization
  - Independent agents execute concurrently using asyncio
  - Dependent agents execute sequentially after dependencies complete
  - Streaming provides real-time feedback without blocking
- **Simplified Architecture** - Reduced complexity and overhead
  - Removed complex coordinator synthesis logic
  - Direct agent-to-agent dependency resolution
  - More efficient execution patterns

## [0.5.1] - 2025-07-16

### Fixed
- **Gemini Authentication** - Updated to use latest Google AI library
  - Replace deprecated `google-generativeai` with `google-genai` library
  - Update GeminiModel to use new `client.models.generate_content` API
  - Add provider-specific model instantiation in ensemble execution
  - Fix type safety for response.text handling
  - Update tests to match new API structure
  - Default to `gemini-2.5-flash` model for better performance
  - Resolves authentication failures with Google Gemini API integration

## [0.5.0] - 2025-07-16

### Added
- **Enhanced Model Profiles** - Complete agent configuration management
  - Added `system_prompt` and `timeout_seconds` fields to model profiles for complete agent configuration
  - Profiles now support complete agent defaults: model, provider, prompts, timeouts, and costs
  - Reduced configuration duplication across ensembles with centralized profile management
  - Backward compatibility maintained - explicit agent configs still override profile defaults

- **Visual Configuration Status Checking** - Real-time configuration health monitoring
  - New `llm-orc config check` command with unified status display and accessibility legend
  - New `llm-orc config check-global` command for global configuration status only
  - New `llm-orc config check-local` command for local project configuration status only
  - Visual availability indicators: 🟢 Ready to use, 🟥 Needs setup
  - Real-time provider availability detection for authenticated providers and Ollama service
  - Ensemble availability checking with dependency analysis against available providers

- **Configuration Reset Commands** - Safe configuration management with data protection
  - New `llm-orc config reset-global` command for global configuration reset
  - New `llm-orc config reset-local` command for local project configuration reset
  - Automatic backup creation with timestamped `.bak` files (default: enabled)
  - Authentication retention during reset operations (default: enabled)
  - Confirmation prompts and `--force` option for safe operation

- **Enhanced Templates and Examples**
  - Updated all validation ensembles to use proper model profiles
  - New optimized example ensembles demonstrating enhanced profile usage
  - Template consistency improvements across global and local configurations
  - Comprehensive specialist profiles for code review, startup advisory, and research scenarios

### Changed
- **Improved Fallback Model Logic** - Enhanced reliability for ensemble execution
  - Fallback models now prioritize free local models for testing reliability
  - Enhanced logging when fallback models are used
  - Error handling improvements when fallback models are unavailable
  - Simplified default model configuration to single "test" fallback for clarity

- **Configuration Display Enhancements** - Better user experience and accessibility
  - Provider availability shown with consistent emoji-based visual hierarchy
  - Default model profiles section with complete resolution chain display
  - Ensemble availability indicators with dependency analysis
  - Consistent formatting across all configuration sections with improved ordering

### Deprecated
- **`llm-orc config show`** - Replaced by comprehensive `config check` commands
  - Functionality preserved but command deprecated in favor of enhanced alternatives
  - Users should migrate to `config check`, `config check-global`, or `config check-local`

### Fixed
- **Model Profile Resolution** - Improved profile loading and error handling
  - Fixed fallback model logic to avoid mock object issues in test environments
  - Enhanced type checking for profile resolution to prevent runtime errors
  - Improved error messages for missing profiles and provider availability

- **Code Quality and Compliance** - Complete linting and formatting compliance
  - Fixed all MyPy type annotation issues for enhanced model profiles
  - Resolved Ruff formatting violations and line length compliance
  - Enhanced test coverage with 13 new comprehensive tests

### Performance
- **Provider Availability Detection** - Efficient real-time status checking
  - Optimized authentication provider detection with error handling
  - Fast Ollama service availability checking with timeout controls
  - Efficient ensemble dependency analysis for large configuration sets

### Security
- **Authentication Preservation** - Safe configuration reset with credential protection
  - Reset commands preserve API keys and OAuth tokens by default
  - Selective authentication retention with `--retain-auth` flag
  - Backup creation before reset operations for data recovery

## [0.4.3] - 2025-07-15

### Changed
- **Template-based Configuration** - Refactored configuration system to use template files
  - Replaced hardcoded default ensembles with template-based approach for better maintainability
  - Added `src/llm_orc/templates/` directory with configurable templates
  - Updated model naming from "fast/production" to "test/quality" for better clarity
  - Enhanced `init_local_config()` to use templates with project name substitution

### Fixed
- **CLI Profile Listing** - Fixed AttributeError in `llm-orc list-profiles` command
  - Added defensive error handling for malformed YAML configurations
  - Improved error messages when profile format is invalid
  - Better handling of legacy config formats

### Performance
- **Test Suite Optimization** - Improved test performance by 25% (11.86s → 8.92s)
  - Fixed synthesis model mocking in ensemble execution tests (140x faster)
  - Reduced script agent timeouts in integration tests
  - Added timeout configurations to prevent slow API calls during testing

## [0.4.2] - 2025-07-15

### Fixed
- **Security Vulnerability** - Updated aiohttp dependency to >=3.12.14 to address GHSA-9548-qrrj-x5pj
- **Authentication System** - Fixed lookup logic in ensemble execution model loading
  - Corrected authentication provider lookup to use model_name as fallback when provider not specified
  - Fixed 4 failing authentication tests by improving lookup_key handling in _load_model method
  - Enhanced OAuth model creation for anthropic-claude-pro-max provider

### Changed
- **CLI Commands** - Simplified OAuth UX by removing redundant commands (issue #35)
  - Removed `llm-orc auth test` command (functionality integrated into auth list --interactive)
  - Removed `llm-orc auth oauth` command (functionality moved to auth add)
  - Removed `llm-orc config migrate` command (automatic migration already handles this)
  - Streamlined authentication workflow with fewer, more focused commands

## [0.4.1] - 2025-07-14

### Enhanced
- **Ensemble List Command** - Enhanced `list` command to display ensembles from both local and global directories
  - Updated to use ConfigurationManager for automatic directory discovery
  - Shows ensembles from multiple configured directories with source indication
  - Automatic migration handling from legacy `~/.llm-orc` location
  - Improved user guidance for configuration setup when no ensembles found
  - Better support for mixed local/global ensemble workflows

## [0.4.0] - 2025-07-13

### Added
- **MCP Server Integration** - Model Context Protocol server implementation
  - Expose llm-orc ensembles as tools via standardized MCP protocol
  - HTTP transport on configurable port (default 3000)
  - Stdio transport for direct process communication
  - New `llm-orc serve <ensemble> --port <port>` command
  - Seamless integration with existing configuration system
  - Enables external tools (coding agents, VS Code extensions) to leverage domain-specific workflows

- **Enhanced OAuth Authentication** - Complete Claude Pro/Max OAuth implementation
  - Anthropic Claude Pro/Max OAuth support with subscription-based access
  - Hardcoded client ID for seamless setup experience
  - PKCE (Proof Key for Code Exchange) security implementation
  - Manual token extraction flow with Cloudflare protection handling
  - Interactive OAuth setup with browser automation
  - Token refresh capabilities with automatic credential updates
  - Role injection system for OAuth token compatibility

- **Enhanced Ensemble Configuration** - CLI override and smart fallback system
  - CLI input now overrides ensemble `default_task` when provided
  - Renamed `task` to `default_task` for clearer semantics (backward compatible)
  - Smart fallback system using user-configured defaults instead of hardcoded values
  - Context-aware model fallbacks for coordinator vs general use
  - Optional `cost_per_token` field for subscription-based pricing models
  - Comprehensive user feedback and logging for fallback behavior

### Changed
- **Authentication Commands** - Enhanced CLI with OAuth-specific flows
  - `llm-orc auth add anthropic` now provides interactive setup wizard
  - Special handling for `anthropic-claude-pro-max` provider with guided OAuth
  - Improved error handling and user guidance throughout OAuth flow
  - Token storage includes client_id and refresh token management

- **Model System** - OAuth model integration and conversation handling
  - `OAuthClaudeModel` class with automatic token refresh
  - Role injection system for seamless agent role establishment
  - Conversation history management for OAuth token authentication
  - Enhanced error handling with automatic retry on token expiration

### Technical
- Added `MCPServer` class with full MCP protocol implementation
- Added `MCPServerRunner` for HTTP and stdio transport layers
- Enhanced `AnthropicOAuthFlow` with manual callback flow and token extraction
- Updated ensemble execution with CLI override logic and smart fallbacks
- Added comprehensive test coverage for MCP server and OAuth enhancements
- Pre-commit hooks with auto-fix capabilities for code quality

### Fixed
- Token expiration handling with automatic refresh and credential updates
- Ensemble configuration backward compatibility while introducing clearer semantics
- Linting and formatting issues resolved with ruff auto-fix integration

## [0.3.0] - 2025-01-10

### Added
- **OAuth Provider Integration** - Complete OAuth authentication support for major LLM providers
  - Google Gemini OAuth flow with `generative-language.retriever` scope
  - Anthropic OAuth flow for MCP server integration
  - Provider-specific OAuth flow factory pattern for extensibility
  - Comprehensive test coverage using TDD methodology (Red → Green → Refactor)
  - Real authorization URLs and token exchange endpoints
  - Enhanced CLI authentication commands supporting both API keys and OAuth

### Changed
- **Authentication System** - Extended to support multiple authentication methods
  - `llm-orc auth add` now accepts both `--api-key` and OAuth credentials
  - `llm-orc auth list` shows authentication method (API key vs OAuth)
  - `llm-orc auth setup` interactive wizard supports OAuth method selection

### Technical
- Added `GoogleGeminiOAuthFlow` class with Google-specific endpoints
- Added `AnthropicOAuthFlow` class with Anthropic console integration  
- Implemented `create_oauth_flow()` factory function for provider selection
- Updated `AuthenticationManager` to use provider-specific OAuth flows
- Added comprehensive OAuth provider integration test suite

## [0.2.2] - 2025-01-09

### Added
- **Automated Homebrew releases** - GitHub Actions workflow automatically updates Homebrew tap on release
  - Triggers on published GitHub releases
  - Calculates SHA256 hash automatically
  - Updates formula with new version and hash
  - Provides validation and error handling
  - Eliminates manual Homebrew maintenance

## [0.2.1] - 2025-01-09

### Fixed
- **CLI version command** - Fixed `--version` flag that was failing with package name detection error
  - Explicitly specify `package_name="llm-orchestra"` in Click's version_option decorator
  - Resolves RuntimeError when Click tried to auto-detect version from `llm_orc` module name
  - Package name is `llm-orchestra` but module is `llm_orc` causing the detection to fail

## [0.2.0] - 2025-01-09

### Added
- **XDG Base Directory Specification compliance** - Configuration now follows XDG standards
  - Global config moved from `~/.llm-orc` to `~/.config/llm-orc` (or `$XDG_CONFIG_HOME/llm-orc`)
  - Automatic migration from old location with user notification
  - Breadcrumb file left after migration for reference

- **Local repository configuration support** - Project-specific configuration
  - `.llm-orc` directory discovery walking up from current working directory
  - Local configuration takes precedence over global configuration
  - `llm-orc config init` command to initialize local project configuration
  - Project-specific ensembles, models, and scripts directories

- **Enhanced configuration management system**
  - New `ConfigurationManager` class for centralized configuration handling
  - Configuration hierarchy: local → global with proper precedence
  - Ensemble directory discovery in priority order
  - Project-specific configuration with model profiles and defaults

- **New CLI commands**
  - `llm-orc config init` - Initialize local project configuration
  - `llm-orc config show` - Display current configuration information and paths

### Changed
- **Configuration system completely rewritten** for better maintainability
  - Authentication commands now use `ConfigurationManager` instead of direct paths
  - All configuration paths now computed dynamically based on XDG standards
  - Improved error handling and user feedback for configuration operations

- **Test suite improvements**
  - CLI authentication tests rewritten to use proper mocking
  - Configuration manager tests added with comprehensive coverage (20 test cases)
  - All tests now pass consistently with new configuration system

- **Development tooling**
  - Removed `black` dependency in favor of `ruff` for formatting
  - Updated development dependencies to use `ruff` exclusively
  - Improved type annotations throughout codebase

### Fixed
- **CLI test compatibility** with new configuration system
  - Fixed ensemble invocation tests to handle new error scenarios
  - Updated authentication command tests to work with `ConfigurationManager`
  - Resolved all CI test failures and linting issues

- **Configuration migration robustness**
  - Proper error handling when migration conditions aren't met
  - Safe directory creation with parent directory handling
  - Breadcrumb file creation for migration tracking

### Technical Details
- Issues resolved: #21 (XDG compliance), #22 (local repository support)
- 101/101 tests passing with comprehensive coverage
- All linting and type checking passes with `ruff` and `mypy`
- Configuration system now fully tested and production-ready

## [0.1.3] - Previous Release
- Basic authentication and ensemble management functionality
- Initial CLI interface with invoke and list-ensembles commands
- Multi-provider LLM support (Anthropic, Google, Ollama)
- Credential storage with encryption support