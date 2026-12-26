# LLM Orchestra Architecture

## Overview

LLM Orchestra is a multi-agent LLM communication system designed for ensemble orchestration and intelligent analysis. The architecture follows a conductor-ensemble pattern where agents can work independently or in complex dependency chains.

## Core Architecture Principles

### Multi-Agent Orchestration
- **Agent Specialization**: Each agent has a specific role and expertise area
- **Dependency-Based Execution**: Agents can depend on other agents using `depends_on` relationships
- **Parallel Execution**: Independent agents run concurrently for optimal performance
- **Automatic Validation**: Circular dependencies and missing dependencies detected at load time

### Performance-First Design
- **Async Parallel Execution**: Uses `asyncio.gather()` for concurrent LLM API calls
- **Resource Optimization**: Mix expensive cloud models with free local models
- **Connection Pooling**: Efficient HTTP client management for API calls
- **Timeout Management**: Per-agent timeout configuration with performance tuning

### Model Abstraction
- **Provider Agnostic**: Support for Anthropic, Google, a llm-orc-owned llama-server router, OpenAI-compatible endpoints, and extensible interfaces
- **Model Profiles**: Named shortcuts combining model + provider + configuration
- **Cost Optimization**: Intelligent routing based on task complexity and model capabilities
- **Authentication Management**: Secure credential storage with OAuth support

## System Components

### Core Execution Engine

#### EnsembleExecutor (`llm_orc/core/execution/ensemble_execution.py`)
- **Phase-based execution**: Resolves dependencies and executes agents in phases
- **Parallel agent coordination**: Multiple agents per phase execute concurrently
- **Fan-out expansion**: Agents with `fan_out: true` are automatically expanded into parallel instances over array results
- **Result synthesis**: Combines agent outputs according to ensemble configuration
- **Error handling**: Graceful degradation with per-agent error isolation
- **Factory construction**: Instantiated via `ExecutorFactory` rather than direct construction

#### AgentExecutionCoordinator (`llm_orc/core/execution/phases/agent_execution_coordinator.py`)
- **Agent lifecycle management**: Spawns, monitors, and coordinates individual agents
- **Timeout enforcement**: Per-agent timeout with graceful termination
- **Model instance management**: Handles provider-specific model instantiation
- **Performance monitoring**: Usage tracking and timing metrics

#### DependencyResolver (`llm_orc/core/execution/phases/dependency_resolver.py`)
- **Dependency graph analysis**: Topological sorting of agent dependencies
- **Circular dependency detection**: Prevents invalid ensemble configurations
- **Phase optimization**: Groups independent agents for parallel execution
- **Input key selection**: When `input_key` is set, selects a specific key from upstream JSON output before passing to consuming agent
- **Validation**: Ensures all dependencies are satisfied

### Fan-Out Execution (Issue #73)

Map-reduce style parallel processing for agents that need to operate on each element of an array independently.

#### FanOutExpander (`llm_orc/core/execution/fan_out/expander.py`)
- **Array detection**: Identifies when upstream agents produce array results (direct lists, JSON arrays, or `{"data": [...]}` script output)
- **Agent expansion**: Creates N indexed copies of the fan-out agent config (`processor[0]`, `processor[1]`, etc.)
- **Chunk metadata**: Each instance receives `_fan_out_chunk`, `_fan_out_index`, `_fan_out_total`, and `_fan_out_original` fields
- **Instance naming**: Pattern `agent_name[index]` with regex-based parsing for normalization

#### FanOutGatherer (`llm_orc/core/execution/fan_out/gatherer.py`)
- **Result collection**: Records per-instance results with success/failure tracking
- **Ordered assembly**: Gathers results into an ordered array under the original agent name
- **Status tracking**: Determines overall status (`success`, `partial`, `failed`)
- **Error reporting**: Per-instance error details for debugging

#### Integration with Phase Execution
Fan-out is woven into the existing phase-based execution pipeline in `EnsembleExecutor`:
1. **Detection**: During phase setup, `FanOutExpander.detect_fan_out_agents()` identifies fan-out agents
2. **Expansion**: Before execution, fan-out agents are replaced with indexed instances in the phase agent list
3. **Input preparation**: `DependencyResolver` builds per-instance input with chunk content and metadata (different formats for script vs LLM agents)
4. **Execution**: Instances execute in parallel alongside other phase agents
5. **Gathering**: After phase completion, `FanOutGatherer` assembles instance results under the original name
6. **Downstream**: Subsequent agents see the gathered result as a normal dependency

### Composable Ensemble Orchestration (ADR-012 through ADR-014)

#### Pydantic Agent Configs (`llm_orc/schemas/agent_config.py`)
- **Typed models**: `LlmAgentConfig`, `ScriptAgentConfig`, `EnsembleAgentConfig` replace `dict[str, Any]`
- **Discriminated union**: `AgentConfig = LlmAgentConfig | ScriptAgentConfig | EnsembleAgentConfig`
- **Parse factory**: `parse_agent_config()` discriminates by key presence (`script`, `ensemble`, `model_profile`)
- **Strict validation**: `extra="forbid"` catches typos and invalid fields at parse time
- **Shared fields**: `BaseAgentConfig` provides `name`, `depends_on`, `fan_out`, `input_key`, `when` (guard predicate), `on_dependency_failure` (`run`\|`skip`, default `skip` — lets a failure-handling node execute despite a failed/skipped dependency, overriding the rule-1 cascade)

#### Predicates (`when:` and `until:`; `llm_orc/core/execution/phases/predicate.py`)
- **Grammar**: a predicate is one or more clauses joined by ` and `; a clause is `${ref}` (truthiness) or `${ref} == <literal>`. It is true when every clause is true. A literal is `true`, `false`, a number, a quoted string, or one bare word. There is no `or`, `not`, or grouping.
- **Quoted literals**: only an unquoted ` and ` separates clauses, so `${a.name} == "salt and pepper"` is one clause.
- **Strict**: anything the grammar cannot read (`or`, `&&`, `!=`, a bare word, an empty or dangling clause) is an error naming the predicate and the clause. `EnsembleLoader` and the composition validator refuse it at load, and `predicate.evaluate` raises if one reaches it.
- **References**: a reference is dot-separated parts, each named. A reference with an empty part (`${c.}`, `${.ok}`, `${a..b}`, `${input.}`) is refused at load and raises at evaluation. A reference the resolver cannot read never counts as a value: `predicate.evaluate` raises instead of treating the reference text as true.
- **`when:` references**: `${node.field}` reads a field of another node's JSON output. The node must be in the ensemble and run in an earlier phase than the guarded node (both refused at load). Phases are the engine's own dependency levels (`DependencyAnalyzer`), so a `depends_on` always qualifies, and so does any node the graph happens to place earlier. A node in the same phase or a later one has no result when the guard is read, so the guard never ran; it is refused and the message says to add the node to `depends_on`. Reading a node you do not depend on works only while the graph keeps it in an earlier phase: a change to the dependencies can move it. A missing field, or a node that was skipped, failed, or answered in prose, resolves to nothing and the guard is false.
- **Fan-out instances**: `${scan[0].ok}` reads one instance of a node with `fan_out: true` (instance names are `name[index]`). `name[N]` is refused when `name` is not a fan-out node. The fan-out node follows the same phase rule as any node.
- **`${input.<field>}`**: reads a field of the ensemble input when it is a JSON object; nested paths work (`${input.opts.deep}`). Non-JSON input or a missing field is false. It needs no `depends_on`, unless the ensemble has a node named `input`: that node shadows the ensemble input for the whole ensemble, so `${input.x}` reads the node and is checked like any other node reference (refused unless the node runs in an earlier phase).
- **`until:` references**: `${field}` or `${a.b}` walk the loop body's output; no node names are checked, but the parts must be named (`${ok.}` is refused at load).
- **Known limits**: a fan-out node referenced without an index (`${scan.ok}`) and an index past the run-time instance count (`${scan[9].ok}` with three instances) resolve to nothing, so the guard is false; load cannot check either. A node whose own name contains brackets cannot be referenced. a well-formed `until:` reference to a field the loop body never emits is not checked, and the loop runs to its bound. Typed literal surprises (`== False`, a `"false"` string being truthy) are unchanged from before the grammar was strict. Evaluating a config built without `EnsembleLoader` aborts the run on the first unreadable predicate; no caller does this.

#### Client effects (`llm_orc/core/execution/effects.py`, `effect_commands.py`, `runners/client_effect_runner.py`)
- **Run node**: `client: run` with `command` (a registry name, literal or `${dep.field}`) and `args` (a mapping of parameters, or one `${dep.field}` that yields the mapping; `args` is supplied whole, so a `${...}` inside the mapping is not resolved). A literal `command` outside the registry is refused at load. A `${}` form is resolved at the phase layer, as a dispatch target is, and checked when it runs; at load it must name a node of an earlier phase, and a node that reads a suspended node this way is suspended. `fan_out` on a `client:` node is refused at load (not supported yet).
- **Write node**: `client: write` with `path` and `content`, each a literal or one `${dep.field}` reference (resolved at the phase layer like a `command`, and checked at load the same way: a reference names a node of an earlier phase, and a literal `path` must already have the scratch bundle shape). After resolution `path` must be exactly `.llm-orc-scratch/<64 lowercase hex>.bundle`, the hex must be the SHA-256 of the content's UTF-8 bytes, and `content` must be a string of at most 1,000,000 characters; anything else fails the node and sends nothing. The call's id is made over `{"path", "sha256"}`, not the content. The pending call carries the content so the caller can send it, and only the root run's result lists it. Every `pending` entry in a saved record, a child run's result or a trace is `{id, kind, path}` for a write (`{id, kind, command}` for a run), and the write node's own result is free of the content; the node that produced the bundle text keeps it in its own response. The node's result is `{"done": true, "path": ..., "output": <the client's text>}`; it does not judge whether the write worked, since the test command refuses a missing or wrong bundle. `fan_out` on it is refused at load and a `loop:` body holding it fails when it runs.
- **Closed registry**: `effect_commands.py` holds the commands (`pytest`, `ruff_check`, `overlay_pytest`) and one parameter type, a list of relative paths. A model never supplies command text; a path with a space, quote, `$;|&`, `..`, a leading `/` or `~`, or a segment starting with `-` is refused.
- **Overlay test**: `overlay_pytest` takes `paths` whose first entry is required and must be a scratch bundle path; the rest are test paths in the usual alphabet. It renders as `python3 -I -c '<program>' <bundle> [test paths...]`, where the program is one fixed constant (`OVERLAY_PROGRAM`) with no single quote and no backslash, so it survives single quoting in POSIX shells and fish; `-I` keeps the program from importing anything out of the working directory. The bundle is a JSON object of relative paths to file contents that a `client: write` node put under `.llm-orc-scratch/`. The program refuses (one `overlay refused: ...` line, code 97, pytest not run) unless the working directory holds `.git`, `pyproject.toml`, `setup.py` or `setup.cfg`; the bundle is readable, is a JSON object of strings, and its raw bytes hash to the file name's stem; no key is empty, absolute, has a `..` segment, starts under `.git/` or `.llm-orc-scratch/`, is a root-level `pytest.py`, or has a basename (compared casefolded) of `conftest.py`, `pytest.ini`, `.pytest.ini`, `pytest.toml`, `.pytest.toml`, `tox.ini`, `setup.cfg`, `pyproject.toml`, `sitecustomize.py` or `usercustomize.py`; no key differs from its own normalised form (`./a.py`, `a//b.py`, `a/`); the tree has at most 20,000 files to copy; each key's real path lies inside the copy; the temporary directory is not inside the tree; pytest's own answer about its configuration in the real tree can be read and stays inside the tree (below); and some interpreter can import pytest. The interpreter is the first of `./.venv/bin/python`, `./venv/bin/python` and `sys.executable` that can (each is probed with `-E -B`, the flags the run uses, so the choice and the run agree); none gives `overlay refused: no interpreter with pytest (tried ...)`. Test edits in a bundle are allowed.
  The program copies the tree (symlinks kept as links; `.git`, `.llm-orc-scratch`, `__pycache__`, `.venv`, `venv`, `node_modules` and the pytest, mypy, ruff and tox caches skipped) into a fresh `llm-orc-overlay-*` directory in the temporary directory and writes the bundle's files over it. Configuration is pytest's own answer: a probe in the real tree (the chosen interpreter, the real root as working directory, the same test paths, 60 second limit) calls `pytest.main` with a plugin whose `pytest_configure` records `config.rootpath` and `config.inipath` and then exits, so nothing is collected. A probe that fails or prints nothing refuses with `overlay refused: could not read pytest configuration`, followed by the last 500 characters of its output; a `rootpath` outside the real root refuses with `overlay refused: pytest root is above the project root: <path>`; an `inipath` outside it refuses with `overlay refused: pytest configuration above the project root: <path>`. An `inipath` inside the tree runs in the copy with `-c <same relative path in the copy>`; no `inipath` runs with `-c` on an empty ini file in the temporary directory outside the copy and `--confcutdir` at the root; both get `--rootdir=<rootpath mapped into the copy>`. Nothing above the temporary directory can configure the run, and nothing is added to the copy. It asks the chosen interpreter for its `sys.path`, and every entry that lies inside the real tree (outside the ignored directory names) is mapped to the same place in the copy; the child's `PYTHONPATH` is those mapped entries in order, then `<copy>/src` when it exists, then `<copy>`, then any existing `PYTHONPATH` with real-tree entries mapped the same way. The tests run in a child process of their own session, started with `-E -B` (no `PYTHON*` variables, no bytecode, the user site kept) and with an empty temporary directory as its working directory, through a small fixed child program. It imports `json`, `os`, `sys` and `pytest` before any path from the copy exists, refuses with code 96 if that `pytest` lives in the copy or if any entry of the new path would shadow it with `pytest.py` or `pytest/__init__.py`, then changes into the copy, puts the import paths (given as JSON in `OVERLAY_PATHS`, and exported as `PYTHONPATH` for processes the tests spawn) at the front of `sys.path` and calls `pytest.main` with a plugin that compares the names of the loaded plugin distributions with the probe's; a difference ends the run with code 96 and `overlay refused: pytest plugins differ from the project run: <names>` with `--rootdir`, `-q -p no:cacheprovider` and the test paths, with bytecode writing off (`-B`, and `PYTHONDONTWRITEBYTECODE` for processes the tests spawn) and a 90 second limit (a suite that takes longer needs test paths). On a timeout, a signal or the end of the run the child's whole process group is sent SIGTERM, then SIGKILL, so a process the tests started does not outlive the run. The refusal reads `overlay refused: pytest is shadowed by <path>`. When pytest is done the child looks at every imported module's file; one whose real path is inside the real tree (outside the ignored names) turns the run into code 96 with `overlay refused: imported from the real tree: <path>`, so a finder or `.pth` entry the mapping cannot see still cannot produce a pass. The last 3,000 characters of the output are printed.
  The last two lines are always `overlay files replaced=<n> created=<m>` (keys that existed in the copy, keys that did not; 0 and 0 for a refusal before the overlay) and `overlay exit=<n> bundle=<stem>` (n is pytest's code, or 128 plus the signal when a signal killed the child; 124 on timeout; 96 for an import from the real tree or a shadowed pytest; 97 for a refusal or an internal error). Output is written with `errors=replace`, so a non-UTF-8 terminal cannot stop the final lines. The process always exits 0, because a client may append its own text after a nonzero exit; the code is on the final line only. `overlay_result(output)` splits on newlines only (dropping one trailing carriage return per line), accepts ASCII digits only, and reads the last two lines as `OverlayResult(exit, stem, replaced, created)`, or None when either is missing or malformed, never a pass. Judging a bundle that replaced nothing, or one that edits tests, is the ensemble's job.
  Cleanup runs in a `finally` that SIGTERM, SIGHUP and SIGINT also reach; once it starts they are ignored, so a second signal cannot cut it short (the final line is still printed, with code 97 and `overlay refused: terminated`): the copy, the bundle and an empty `.llm-orc-scratch` go. After SIGKILL the bundle and the copy stay until the next overlay run, which first removes `llm-orc-overlay-*` directories and `.llm-orc-scratch/*.bundle` files older than one hour (other than its own bundle). A second run of the same line finds no bundle and refuses; the caller's ledger answers a repeated request from the first result, so the client is not asked twice. The working tree is not touched. Recorded limits: an absolute symlink pointing into the tree's own files is refused; tcsh and Windows shells are not supported; an uninstalled src-layout project that itself declares a pytest plugin entry point is refused by the plugin comparison; the rendered command line is about 12,000 characters, long for a client's permission prompt; a root pytest configuration file that is a symlink to outside the tree is refused; `PYTEST_ADDOPTS` path overrides on a project with no configuration resolve differently in the copy and may fail; a test that calls `os._exit(0)` defeats the run as it defeats plain pytest; tests that need `.git` or `node_modules` fail in the copy; and an in-tree virtualenv under another name than `.venv` or `venv` is copied.
- **Suspension**: the node looks its call up in the ledger of an `EffectContext` attached to the executor, under an id made of the prefix `call_fx`, the context's nonce and a digest of the turn salt, the nonce, the node path and the arguments (39 characters; the engine treats the nonce as an opaque token of 12 lowercase hex characters that the caller supplies, and `nonce_of` reads it back from an id). No answer: the call is added to `pending` and the node's result is `suspended` (outcome `suspended`: not ok, not blocking, not neutral, and not an error). A node with a suspended dependency, or whose `when:` reads a suspended node, is suspended too, ahead of the cascade rule, `on_dependency_failure: run` and the predicate. The run ends cleanly with `pending` holding the calls; a later run whose ledger has the answers carries on. `pending` is non-empty exactly when some node is suspended. A record in the ledger at the call's id whose kind or arguments differ from the call issued fails the node (nothing from it is passed on). A run with any suspended node has top-level status `suspended` (not `completed`), no deliverable, no output validation, and its pending calls on the result and saved record as `{id, kind, command}` (`{id, kind, path}` for a write, whose content only the result carries); a run with none is unchanged. A run can be both suspended and have errors (`has_errors` true when a node failed), so a caller tests `status == "suspended"` before `has_errors`. An `EffectContext` needs a non-empty turn salt and a well-formed nonce.
- **Children**: a child run started by `ensemble:` or `dispatch:` shares the context, with the node path extended. A child with a suspended node makes its parent node suspended, and the parent node keeps the child's result as its `response` (the same JSON a completed child leaves there, so each child node's status and, for nodes that ran, its response and usage are in the record, and a suspended grandchild sits inside its parent's copy in the same way). The node's own outcome, the pending calls and what the client receives do not change. When the child run also has a failed node, the parent node reports `has_errors` true, and so does the parent run, while the node stays suspended (the answer is still owed). A request that completes the child records every node as usual; nodes answered on an earlier request come back from the memo or from a script's rerun. A fan-out whose gathered instances include a suspended one is suspended whatever the others did (failed instances still set `has_errors`), so nothing downstream runs on part of it; its `response` is the list of instance responses, a suspended `ensemble:` or `dispatch:` instance is its child result in the same way, and `None` for a suspended `client:` instance. A `loop:` body holding a `client:` node fails with a "not supported yet" error.
- **No context**: a plain `invoke` (CLI, MCP) attaches none, and the node fails with a clear error.

#### EnsembleAgentRunner (`llm_orc/core/execution/runners/ensemble_runner.py`)
- **Recursive execution**: Resolves ensemble references and executes child ensembles
- **Infrastructure sharing**: Child executors share config manager, credential storage, and model factory
- **State isolation**: Fresh usage collector, event queue, and streaming tracker per child execution
- **Depth limiting**: Configurable maximum nesting depth (default: 5) prevents unbounded recursion
- **Cycle detection**: Cross-ensemble reference cycles detected at load time via DFS in `EnsembleLoader`

#### Input Key Selection (ADR-014)
- **Consumer-side routing**: `input_key` field on `BaseAgentConfig` selects a specific key from upstream JSON output
- **DependencyResolver integration**: `_apply_input_key_selection()` replaces the first dependency's response with the selected value
- **FanOutCoordinator integration**: `_select_key_array()` extracts the array for fan-out expansion from keyed output
- **Error handling**: Missing key or non-dict upstream produces runtime error messages
- **Composition**: `input_key` + `fan_out` enables the classify → route → expand pattern

### Script Agent Infrastructure

#### ScriptAgent (`llm_orc/agents/script_agent.py`)
- **JSON I/O Support**: Structured input/output communication with scripts
- **Script Resolution**: Automatic discovery and path resolution for project scripts
- **Parameter Injection**: Configuration parameters passed as JSON to scripts
- **Context Sharing**: Results from script agents become context for LLM agents

#### ScriptResolver (`llm_orc/core/execution/scripting/resolver.py`)
- **One lookup**: a run, preflight, shipping, `scripts test` and the script tools and routes resolve a name through it
- **Where a name starts**: the project's folder, the nearest upwards that holds `.llm-orc`; see [Script Management](cli-reference.md#script-management)
- **Listing**: the scripts in the scripts folders, each with the file a run finds for its name

#### ArtifactManager (`llm_orc/core/execution/artifact_manager.py`)
- **Execution Persistence**: Saves ensemble results to structured artifact directories
- **Timestamped Storage**: Creates versioned execution records with timestamps
- **Markdown Generation**: Converts execution results to readable markdown reports
- **Latest Symlinks**: Maintains easy access to most recent execution results

### Library Integration

#### LLM Orchestra Library (`llm-orchestra-library/` submodule)
- **Primitive Scripts**: Reusable building blocks for common operations
  - File operations: Read/write files with JSON I/O
  - User interaction: Human-in-the-loop workflows  
  - Data transformation: JSON manipulation and formatting
  - Control flow: Loops, replication, and conditional execution
- **Specialized Scripts**: Domain-specific tools
  - Network science: Topology generation and analysis
  - Research: Statistical tests and experimental design
- **Library Management**: Dynamic source configuration
  - Read from this machine only: [Library Source Configuration](cli-reference.md#library-source-configuration) says where
  - `core/config/library_source.py` finds the folder for the library commands, the MCP library tools and first-start setup; `LibraryHandler` lists, shows and copies from it

### Configuration System

#### EnsembleConfig (`llm_orc/core/config/ensemble_config.py`)
- **YAML-based configuration**: Human-readable ensemble definitions
- **Model profile resolution**: Expands named profiles to full configurations
- **Configuration hierarchy**: Local project configs override global configs
- **Validation**: Schema validation and dependency checking

#### ModelProfiles (`llm_orc/core/config/config_manager.py`)
- **Named configurations**: Simplified model + provider + settings combinations
- **Generation parameters**: `temperature`, `max_tokens`, and provider-specific `options` per profile, overridable per agent
- **Cost tracking**: Built-in cost information for budget management
- **Override support**: Allow agent-specific overrides of profile defaults
- **Provider availability**: Automatic detection of available providers

### Provider Integration

#### Model Abstractions (`llm_orc/models/`)
- **Base interface**: Common API across all model providers
- **Provider-specific implementations**: Anthropic, Google, OpenAI-compatible (which the llama-server router speaks) support
- **Authentication handling**: OAuth flows and API key management
- **Response streaming**: Real-time progress updates during execution

#### ModelFactory (`llm_orc/core/models/model_factory.py`)
- **Dynamic instantiation**: Creates model instances based on configurations
- **Parameter forwarding**: Passes `temperature`, `max_tokens`, `base_url`, and `options` from merged config to model constructors; profile and agent `options` are deep-merged (agent keys win)
- **Provider routing**: Determines appropriate provider for model requests; supports scoped provider names (`openai-compatible/<scope>`)
- **Connection management**: Handles HTTP clients and connection pooling
- **Error recovery**: Fallback strategies for provider failures

### Application Service Layer

#### OrchestraService (`llm_orc/services/orchestra_service.py`)
Shared application service composing all handlers. The MCP server, the web API and the CLI commands that need it (`invoke` and `library` among them) delegate to this service for ensemble management, execution, and configuration. Owns all handler instances, `ConfigurationManager`, `EnsembleLoader`, and `ArtifactManager`.

#### ProjectContext (`llm_orc/mcp/project_context.py`)
Frozen dataclass grouping `project_path` and `ConfigurationManager` into a single immutable value object. When `set_project` is called, a new `ProjectContext` is created and propagated atomically to all handlers.

#### ExecutorFactory (`llm_orc/core/execution/executor_factory.py`)
Centralizes `EnsembleExecutor` construction. `create_root_executor()` builds a fresh executor with all collaborators; `create_child_executor()` shares immutable infrastructure (config, credentials, model factory) while isolating mutable state.

### Typed Result Models (`llm_orc/core/execution/result_types.py`)
- **AgentResult**: Typed dataclass replacing `dict[str, Any]` for individual agent results (`status`, `response`, `error`, `model_substituted`)
- **ExecutionMetadata**: Accumulated execution metadata (`agents_used`, `started_at`, `duration`, usage, fan-out stats)
- **ExecutionResult**: Top-level execution result composing `AgentResult` instances and `ExecutionMetadata`

### MCP Server Integration

#### MCPServer (`llm_orc/mcp/server.py`)
LLM Orchestra implements a Model Context Protocol (MCP) server using the FastMCP SDK, enabling integration with MCP clients. MCPServer is a thin protocol adapter that delegates all operations to `OrchestraService`.

**Resources** (read-only data access):
- `llm-orc://ensembles` - List all available ensembles with metadata
- `llm-orc://ensemble/{name}` - Get complete ensemble configuration
- `llm-orc://profiles` - List the model profiles a run can use, each with the `path` of the file that defines it
- `llm-orc://artifacts/{ensemble}` - List one ensemble's saved runs
- `llm-orc://artifact/{ensemble}/{id}` - One saved run (a name's folders are written with `%2F`)
- `llm-orc://metrics/{ensemble}` - Get aggregated metrics (success rate, avg cost, duration)

**Tools** (34 total, organized by category):

*Core Execution:*
- `invoke` - Execute ensemble with streaming progress, saves artifacts automatically
- `list_ensembles` - List all ensembles from local/library/global sources
- `validate_ensemble` - Validate config, profiles, and dependencies
- `update_ensemble` - Modify ensemble config (supports dry-run and backup; `scope` selects which copy)

*Provider Discovery:*
- `get_provider_status` - Show available providers and the models the local router serves
- `check_ensemble_runnable` - Preflight the ensemble's whole closure: per-dependency status and resolve hint

*Ensemble CRUD:*
- `create_ensemble` - Create new ensemble from scratch or template (`scope`: `project` default, or `global` to write under `~/.config/llm-orc`)
- `delete_ensemble` - Delete ensemble (requires confirmation) (`scope` selects which copy)

*Profile CRUD:*

These four tools and the `/api/profiles` routes are built from one table (`services/profile_operations.py`), so both take the same declared settings. What they refuse is listed in the [CLI reference](cli-reference.md#tools). Over REST a request that does not fit what the call declares answers 422, and a call the service refuses answers 404 when the name is nowhere, else 400.

- `list_profiles` - List the profiles a run can use, each with its `path`, with optional provider filter
- `create_profile` - Create new model profile (`scope`: `project` default, or `global` to write under `~/.config/llm-orc`)
- `update_profile` - Update existing profile (`scope` selects which copy)
- `delete_profile` - Delete profile (requires confirmation) (`scope` selects which copy)

*Script Management:*
- `list_scripts` - The scripts in the scripts folders
- `get_script` - One script's file and source, by name
- `test_script` - Run a script on the file and input a run would use
- `create_script` - Create a new Python script (`scope`: `project` default, or `global` to write under `~/.config/llm-orc`)
- `delete_script` - Delete script (requires confirmation) (`scope` selects which copy)

*Library Operations:*
- `library_browse` - Browse library ensembles and scripts
- `library_copy` - Copy from library to local project
- `library_search` - Search library by keyword
- `library_info` - Get library metadata and statistics

*Artifact Management:*

These tools and the `/api/artifacts` routes are built from one table (`services/artifact_operations.py`), and `llm-orc artifacts list` and `show` ask the same service. A run's id is its ensemble's name with its folders, a slash, and the run's timestamp.

- `list_artifacts` - The ensembles that have saved runs
- `list_artifact_runs` - One ensemble's saved runs, newest first
- `read_artifact` - One saved run
- `analyze_execution` - Count a saved run's agents that succeeded and that did not
- `delete_artifact` - Delete one saved run
- `cleanup_artifacts` - Delete old runs (supports dry-run)

*Help:*
- `get_help` - Get comprehensive documentation (directory structure, schemas, workflows)

**Streaming Support**:
The `invoke` tool streams progress via FastMCP Context:
- `ctx.report_progress(completed, total)` - Agent completion progress
- `ctx.info()` / `ctx.warning()` / `ctx.error()` - Event logging
- Events: `execution_started`, `agent_started`, `agent_completed`, `execution_completed`

**Artifact Storage**:
Executions via MCP automatically save artifacts to `.llm-orc/artifacts/{ensemble}/{timestamp}/`:
- `execution.json` - Full execution data with results, metrics, and resource usage
- `execution.md` - Human-readable markdown report
- `latest` symlink - Points to most recent execution

**Architecture follows ADR-009**: MCP Server Architecture

## Data Flow Architecture

### Request Processing Pipeline

```
User Input → Ensemble Config → Dependency Resolution → Phase Execution → Result Synthesis
     ↓              ↓                    ↓                   ↓               ↓
   CLI/API    YAML Parser      Topological Sort      Async Parallel     JSON/Text
```

### Agent Execution Flow

#### LLM Agent Flow
```
Agent Config → Model Profile → Provider Instance → LLM API Call → Response Processing
      ↓              ↓              ↓                ↓               ↓
  Validation    Model + Auth    HTTP Client      Stream Handler    Usage Tracking
```

#### Script Agent Flow
```
Agent Config → Script Resolution → Process Execution → JSON I/O → Result Processing
      ↓              ↓                  ↓              ↓             ↓
  Validation    Script Discovery   Subprocess Call   Data Exchange  Usage Tracking
```

#### Agent Type Detection
- **Pydantic isinstance dispatch**: `_execute_agent` routes by `isinstance` on typed config models
  - `ScriptAgentConfig` → Script agent execution
  - `LlmAgentConfig` → LLM agent execution
  - `EnsembleAgentConfig` → Ensemble agent (child ensemble) execution
  - `ClientEffectAgentConfig` → Client effect (a command the client of a serve runs or a scratch file it writes; see Client effects)
- **Parse-time discrimination**: `parse_agent_config()` selects the correct type by key presence (`client`, `script`, `ensemble`, `model_profile`)
- **Hybrid Workflows**: Script agents can provide context data for LLM and ensemble agents

### Dependency Resolution

```
Ensemble → Agent Dependencies → Dependency Graph → Execution Phases → Parallel Groups
    ↓            ↓                    ↓                 ↓               ↓
   YAML      depends_on fields   Topological Sort   Phase Groups    Async Tasks
```

## Performance Characteristics

### Execution Performance
- **Async Parallel**: 3-15x faster than sequential execution
- **I/O Optimization**: Efficient handling of LLM API latency (1-2 seconds)
- **Resource Efficiency**: Minimal memory overhead (<0.2MB per agent)
- **Scalability**: Performance scales linearly with agent parallelism

### Cost Optimization
- **Model Mixing**: Use free local models for systematic analysis
- **Strategic Routing**: Reserve expensive models for synthesis and strategic insights
- **Usage Tracking**: Real-time token counting and cost estimation
- **Intelligent Defaults**: Cost-effective model profiles for common use cases

## Integration Patterns

### CLI Integration
- **Pipe Support**: `cat code.py | llm-orc invoke code-review`
- **Multiple Output Formats**: Rich, JSON, and text output modes
- **Real-time Streaming**: Progress updates during ensemble execution
- **Configuration Management**: Global and local config hierarchies
- **Script Management**: `scripts test` runs one script as a run would
- **Artifact Management**: `artifacts list`, `artifacts show` commands for execution result inspection

### API Integration
- **HTTP API**: Web UI exposes REST-style routes via FastAPI (no stable public contract yet)
- **Authentication**: API key and OAuth-based access control
- *(WebSocket support and batch processing are not yet implemented)*

### Library Integration
- **Python Package**: Direct import and programmatic usage
- **Configuration Objects**: Programmatic ensemble construction
- **Event Hooks**: Custom handlers for execution lifecycle events
- **Extension Points**: Plugin architecture for custom providers

## Security Architecture

### Credential Management
- **Encrypted Storage**: API keys stored with AES encryption
- **Secure Defaults**: No credentials in configuration files
- **OAuth Integration**: Modern authentication flows for cloud providers
- **Credential Isolation**: Per-provider credential management

### API Security
- **TLS Required**: All external API calls use HTTPS
- **Timeout Protection**: Prevents hanging connections
- **Input Validation**: Sanitization of user inputs and configurations
- **Error Handling**: No credential leakage in error messages

## Extensibility

### Provider Plugins
- **Base Interface**: `llm_orc.models.base.ModelInterface` for new providers
- **Configuration Schema**: Standardized provider configuration format
- **Testing Framework**: Common test patterns for provider validation
- *(Dynamic provider registration system is not yet implemented)*

### Output Formatters
- **Pluggable Outputs**: Custom result formatters beyond text/JSON
- **Template System**: Configurable output templates
- **Integration Hooks**: Custom processing for specific output needs
- **Streaming Support**: Real-time formatting during execution

### Analysis Extensions
- **Custom Agents**: Domain-specific agent implementations
- **Script Agent Integration**: Execute custom scripts as agents with JSON I/O
- **Analysis Pipelines**: Multi-stage processing workflows combining scripts and LLMs
- **Result Processors**: Custom synthesis and aggregation logic
- **Hybrid Workflows**: Script agents providing context and data for LLM processing
- **Metrics Collection**: Performance and quality measurement hooks

## Testing Architecture

### Unit Testing
- **Pytest Framework**: Comprehensive test coverage across all components
- **Mock Providers**: Test doubles for LLM API calls
- **Configuration Testing**: Validation of YAML configurations and model profiles
- **Error Scenario Testing**: Exception handling and graceful degradation

### Integration Testing
- **Real API Testing**: Validation against actual LLM providers
- **End-to-End Workflows**: Complete ensemble execution testing
- **Performance Testing**: Benchmark parallel execution improvements
- **Configuration Integration**: Test global/local config hierarchies

### Continuous Integration
- **Automated Testing**: Full test suite on every commit
- **Coverage Reporting**: Maintain high test coverage standards
- **Performance Regression**: Detect execution time regressions
- **Security Scanning**: Credential handling and dependency vulnerabilities