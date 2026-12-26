# CLI & Configuration Reference

The complete command and configuration reference for LLM Orchestra. For a
quick orientation, start with the [README](../README.md); `llm-orc --help`
is always current for flags.

## Using LLM Orchestra

#### Basic Usage
```bash
# List available ensembles
llm-orc list-ensembles

# List available model profiles
llm-orc list-profiles

# Get help for any command
llm-orc --help
llm-orc invoke --help
```

#### Invoke Ensembles
```bash
# Analyze code from a file (pipe input)
cat mycode.py | llm-orc invoke code-review

# Provide input directly
llm-orc invoke code-review --input "Review this function: def add(a, b): return a + b"

# JSON output for integration with other tools
llm-orc invoke code-review --input "..." --output-format json

# Use a specific directory: a folder of ensemble files, or a config
# directory (a config.yaml next to an ensembles/ subdirectory). A config
# directory scans only its ensembles/ subdirectory, so config.yaml,
# credentials.yaml and profiles/ are never read as ensembles.
llm-orc invoke code-review --config-dir ./custom-config

# Enable streaming for real-time progress (enabled by default)
llm-orc invoke code-review --streaming
```

### Preflight, bind and pull

Every `llm-orc invoke` (and `llm-orc validate run`) goes through the same
preflight gate as REST and MCP. An ensemble this host cannot run is
refused before any agent starts, with a table of what is unmet, and the
command exits 1. Two options resolve the common cases:

```bash
# Run profile name "seat" on this host's profile "general" for this run
llm-orc invoke code-review --bind seat=general --input "..."

# Download a model that is listed but not yet pulled, then run
llm-orc invoke code-review --pull --input "..."

# Gate and print the full dependency table, run nothing (exit 0 if runnable)
llm-orc invoke code-review --preflight
```

### Running an Ensemble on a Remote Serve

`--remote` ships a local ensemble, its child ensembles and its scripts to
another llm-orc serve as one request and prints the result as a local
run's. Nothing is installed on the remote; everything injected is removed
when the run ends. Three steps need no prior knowledge of the remote:

```bash
# 1. Which remotes are configured, and is each one up?
llm-orc remotes

# 2. What would the remote be missing for this ensemble? Runs nothing there.
llm-orc invoke code-review --remote mini --preflight

# 3. Run it (a name from `remotes:` in ~/.config/llm-orc/config.yaml, or a URL)
llm-orc invoke code-review --remote mini --input "..."

# Bind a role the remote lacks, or ship a local profile definition
llm-orc invoke code-review --remote mini --bind seat=general
llm-orc invoke code-review --remote mini --with-profile seat

# Keep the closure on the remote so it can be run there by name
llm-orc invoke code-review --remote mini --persist global --input "..."
```

A script that imports or runs a file beside it must list that file in a
`# /// llm-orc` block, or the remote will not have it (see
[Script Files Block](#script-files-block) below). What ships, what is
refused before sending, exit codes and bundles are in
[docs/serving.md](serving.md), from "A script's files block" to "Bundles".

### Output Formats

LLM Orchestra supports three output formats for different use cases:

#### Rich Interface (Default)
Interactive format with real-time progress updates and visual dependency graphs:

```bash
llm-orc invoke code-review --input "def add(a, b): return a + b"
```

#### JSON Output
Structured data format for integration and automation:

```bash
llm-orc invoke code-review --output-format json --input "code to review"
```

Returns complete execution data including results, metadata, dependency
information, and the caller contract fields:

- `status`: `"success"` or `"error"` — never a raw internal status string.
- `has_errors`: the same information as `status`, as a boolean.
- `deliverable`: the terminal agent's response, or `null` when no terminal
  agent succeeded (an intermediate agent's output never stands in for it).

The process exits non-zero whenever `status` is `"error"` — in every output
format, not just JSON — so `llm-orc invoke ... && next-step` and `$?` work as
expected even when using the Rich or text interface.

#### Text Output  
Clean, pipe-friendly format for command-line workflows:

```bash
llm-orc invoke code-review --output-format text --input "code to review"
```

Plain text results perfect for piping and scripting: `llm-orc invoke ... | grep "security"`

#### Configuration Management
```bash
# Initialize local project configuration
llm-orc config init --project-name my-project

# Check configuration status with visual indicators
llm-orc config check                # Global + local status with legend
llm-orc config check-global        # Global configuration only  
llm-orc config check-local         # Local project configuration only

# Reset configurations with safety options
llm-orc config reset-global        # Reset global config (backup + preserve auth by default)
llm-orc config reset-local         # Reset local config (backup + preserve ensembles by default)

# Advanced reset options
llm-orc config reset-global --no-backup --reset-auth       # Complete reset including auth
llm-orc config reset-local --reset-ensembles --no-backup   # Reset including ensembles

```

### Script Management

A script's name is what an ensemble writes in `script:`, with its folders and its ending, such as `cat/who.py`. A run, `scripts test`, the web page, REST and the script tools find the same file for it.

```bash
# Test a script: prints the file it found, then what the script wrote
echo "hello" > example.txt
llm-orc scripts test primitives/file-ops/read_file.py --parameters '{"path": "example.txt"}'
```

`scripts test` starts the script as a run starts an ensemble's first agent: the same JSON on stdin ([What a script receives](primitive-script-development.md#what-a-script-receives)), the same `INPUT_DATA`, `INPUT_TEXT` and `AGENT_PARAMETERS`, the same time limit. The input is `--input`, else what `invoke` takes with none given (piped text, else its stock sentence). A script fails by its exit code, or by printing `"success": false` or an `error`. Then `scripts test` says which on its last line and exits 1, and the web page, REST and `test_script` answer `success: false`. It takes any name a run takes, an absolute path included. Interactive scripts are not prompted for.

A name starts from the project's folder, the nearest one upwards that holds `.llm-orc` (the current directory with no project), so a subfolder finds the same files. The script still runs in the current directory. The folders searched, first first: a run's own shipped scripts, `.llm-orc/scripts/`, `.llm-orc/`, the project's folder, the installed package (for `primitives/...`), `llm-orchestra-library/` in the project's folder, the global `scripts/`, and the scripts packaged with llm-orc. A name with no slash and no script ending is a file in the project's folder, else text run in a shell.

The web page, `GET /api/scripts` and the script tools list and open the files in the scripts folders: `.llm-orc/scripts/`, the global `scripts/`, the library's `scripts/`, and what ships with llm-orc. Each row's `scope` says which (`project`, `global`, `library`, `packaged`). They refuse a name that climbs (`..`), an absolute path, a leading `__`, and a file a run finds elsewhere.

With `llm-orc web` running, the test route takes a JSON body, `{}` at least:

```bash
curl -X POST http://127.0.0.1:8765/api/scripts/primitives%2Ffile_ops%2Fread_file.py/test -H 'content-type: application/json' -d '{"parameters": {"path": "example.txt"}}'
```

### Saved Runs

A run that finishes is saved, except a run of an ensemble sent inline with the request, as `--remote` sends it, unless you keep its closure there with `--persist`. A run's id is its ensemble's name with its folders, a slash, and the run's timestamp, such as `grp/nested/20261225-152232-075`.

```bash
# Ensembles that have saved runs, by their names with folders
llm-orc artifacts list

# The newest run: when it ran, its status, and each agent's result or error
llm-orc artifacts show grp/nested

# One run, by its id or by its timestamp
llm-orc artifacts show grp/nested/20261225-152232-075
llm-orc artifacts show grp/nested --execution 20261225-152232-075
```

Both take `--format json`, and `show` then prints what `GET /api/artifacts/{artifact_id}` answers: the saved record, plus `id`, `artifact_id`, `timestamp` (ISO, in the local zone of the machine that answers; when the record holds only a clock time, that time with no zone), `duration` and `agents`. A run whose record is damaged is `unreadable` in the lists of runs that REST, the tools and the web page give, and asking for it says so.

### MCP Server

LLM Orchestra includes a Model Context Protocol (MCP) server that exposes ensembles, artifacts, and metrics as MCP resources. This enables integration with MCP clients and other tools.

#### Quick Start

1. Add `.mcp.json` to your project root:
```json
{
  "mcpServers": {
    "llm-orc": {
      "command": "uv",
      "args": ["run", "llm-orc", "mcp", "serve"]
    }
  }
}
```

2. Restart the MCP client - MCP tools appear as `mcp__llm-orc__*`

3. Try it:
```
mcp__llm-orc__get_help              # Get full documentation
mcp__llm-orc__get_provider_status   # Check which models are available
mcp__llm-orc__list_ensembles        # See available ensembles
```

#### Resources (Read-Only Data)

| Resource | Description |
|----------|-------------|
| `llm-orc://ensembles` | List all available ensembles with metadata |
| `llm-orc://ensemble/{name}` | Get specific ensemble configuration |
| `llm-orc://profiles` | List the model profiles a run can use, each with its `path` |
| `llm-orc://artifacts/{ensemble}` | List one ensemble's saved runs, newest first |
| `llm-orc://artifact/{ensemble}/{id}` | One saved run; `latest` as the id means the newest |
| `llm-orc://metrics/{ensemble}` | Get aggregated metrics (success rate, cost, duration) |

In these three, write the slashes of a name in a folder as `%2F` (`llm-orc://artifacts/grp%2Fnested`). `llm-orc://artifacts/{ensemble}` is an empty list for an ensemble with no saved runs.

#### Tools

**Core Execution**
| Tool | Description |
|------|-------------|
| `invoke` | Execute ensemble with streaming progress, saves artifacts automatically. Returns `status` ("success"/"error"), `has_errors`, `results`, and `deliverable` (`null` unless a terminal agent succeeded) — the same caller contract REST and `--output-format json` report. |
| `list_ensembles` | List all ensembles from local/library/global sources |
| `validate_ensemble` | Check config validity, profile availability, and dependencies |
| `update_ensemble` | Modify ensemble config (supports dry-run and backup; `scope` selects which copy) |

**Provider Discovery** - Check what's available before running
| Tool | Description |
|------|-------------|
| `get_provider_status` | Show available providers and the local router's models |
| `check_ensemble_runnable` | Preflight the ensemble's whole closure: per-dependency status and resolve hint; with `remote`, ship the closure and ask that remote (stdio server only) |
| `list_remotes` | The configured remotes with a live health probe (stdio server only) |

**Ensemble Management**
| Tool | Description |
|------|-------------|
| `create_ensemble` | Create new ensemble from scratch or template (`scope`: `project` default, or `global` to write under `~/.config/llm-orc`) |
| `delete_ensemble` | Delete ensemble (requires confirmation) (`scope` selects which copy) |

**Profile Management**
| Tool | Description |
|------|-------------|
| `list_profiles` | List the profiles a run can use, each with its `path`, with optional provider filter |
| `create_profile` | Create new model profile (`scope`: `project` default, or `global` to write under `~/.config/llm-orc`) |
| `update_profile` | Update existing profile (`scope` selects which copy) |
| `delete_profile` | Delete profile (requires confirmation) (`scope` selects which copy) |

The four profile tools refuse an argument they do not declare, or one in the wrong place. The exception is `changes` on `update_profile`, which checks the type of the declared settings, refuses the call's own fields and writes any other key as given, and a null as null. The REST update has no `changes`: its body takes `scope` and the declared settings, refuses any other key and ignores a null setting. `update_profile` and `delete_profile` act on the file `<name>.yaml`; for a listed profile without one (a `config.yaml` entry, or a file of another name) they refuse and name a file: `<name>.yaml` in another tier (the other scope, the library, the packaged files) if one has it, else the file that defines the profile.

**Script Management**
| Tool | Description |
|------|-------------|
| `list_scripts` | The scripts in the scripts folders (`category`: only names starting with that folder) |
| `get_script` | One script's file and source (`name`) |
| `test_script` | Run one script as a run would (`name`, `input`, `parameters`) |
| `create_script` | Create a Python script (`name` ending in `.py`, `template`; `scope`: `project` default, or `global` to write under `~/.config/llm-orc`) |
| `delete_script` | Delete a script (`name`, requires `confirm: true`; `scope` selects which copy) |

A script's `name` is described under [Script Management](#script-management). These tools refuse an argument they do not declare. `GET /api/scripts`, `GET /api/scripts/{name}` and `POST /api/scripts/{name}/test` are built from the same table; send the name's slashes as `%2F` or as they are.

Reads merge project, library and global (for profiles, `list_profiles`, `/api/profiles`, `llm-orc://profiles` and runs leave the library out; `validate_ensemble` and promotion still read it); writes go to exactly one scope. A name that exists only in another scope is an error naming where it lives.

**Library Operations**
| Tool | Description |
|------|-------------|
| `library_browse` | Browse library ensembles and scripts |
| `library_copy` | Copy from library to local project |
| `library_search` | Search library by keyword |
| `library_info` | Get library metadata and statistics |

> **Library tools read a local copy of the library.** They never fetch from GitHub. [Library Source Configuration](#library-source-configuration) says where they look. `library_info` says which library it is, or `exists: false` with none; `library_browse`, `library_copy` and `library_search` refuse with no library. `library_browse` takes a `category`: for ensembles a folder under `ensembles/` (nested ones work), for scripts the name of the folder the script is in. Its ensemble rows carry `source`, which is what `library_copy` takes. A copied ensemble's file is named after its `name:` unless `destination` is given.

**Artifact Management**
| Tool | Description |
|------|-------------|
| `list_artifacts` | The ensembles that have saved runs |
| `list_artifact_runs` | One ensemble's saved runs (`ensemble_name`), newest first |
| `read_artifact` | One saved run (`artifact_id`); `latest` in the timestamp's place means the newest |
| `analyze_execution` | Count a saved run's agents that succeeded and that did not (`artifact_id`) |
| `delete_artifact` | Delete one saved run (`artifact_id`, requires `confirm: true`) |
| `cleanup_artifacts` | Delete runs older than `older_than_days` (30), of one ensemble or all; a dry run unless `dry_run` is false |

A run's id is its ensemble's name with its folders, a slash, and the run's timestamp. These tools refuse an argument they do not declare. The `/api/artifacts` routes are built from the same table: a GET path that ends in a slash and a run's timestamp is a run, any other is an ensemble, and a run or an ensemble that is not there answers 404.

**Help**
| Tool | Description |
|------|-------------|
| `get_help` | Get comprehensive docs: directory structure, schemas, workflows |

#### Example Workflow

```
# 1. Check what's available
mcp__llm-orc__get_provider_status
# → Shows the llama-server router with qwen3-8b, qwen3-14b models

# 2. Find an ensemble (search matches a stretch of the name or description,
#    so "code review" finds nothing where "security" does)
mcp__llm-orc__library_search query="security"
# → Returns a result whose source is "ensembles/code-analysis/security-review.yaml"

# 3. Check if it can run locally
mcp__llm-orc__check_ensemble_runnable ensemble_name="security-review"
# → Shows which profiles need local alternatives
# (if this says "Ensemble not found", do step 4 first: see Library Path Configuration)

# 4. Copy and adapt (source path is relative to library root)
mcp__llm-orc__library_copy source="ensembles/code-analysis/security-review"
mcp__llm-orc__update_ensemble ensemble_name="security-review" changes={"add_agents": [{"name": "summary", "model_profile": "default", "depends_on": ["security-architect"]}]} dry_run=false

# 5. Run it
mcp__llm-orc__invoke ensemble_name="security-review" input_data="Review this code..."
```

#### CLI Usage

```bash
# Start MCP server (stdio transport for MCP clients)
llm-orc mcp serve

# Start with HTTP transport for debugging
llm-orc mcp serve --transport http --port 8080
```


## Ensemble Library

Looking for pre-built ensembles? Check out the [LLM Orchestra Library](https://github.com/mrilikecoding/llm-orchestra-library) - a curated collection of analytical ensembles for code review, research analysis, decision support, and more.

### Library CLI Commands

LLM Orchestra includes built-in commands to browse and copy ensembles from the library:

```bash
# Browse all available categories
llm-orc library categories
llm-orc l categories  # Using alias

# Browse ensembles in a specific category
llm-orc library browse code-analysis

# Show detailed information about an ensemble
llm-orc library show code-analysis/security-review

# Copy an ensemble to your local configuration
llm-orc library copy code-analysis/security-review

# Copy an ensemble to your global configuration
llm-orc library copy code-analysis/security-review --global
```

`browse` prints what to type after the category, for `show` and `copy`. `copy` writes to the project you are in (the nearest `.llm-orc` at or above the current directory) and prints the path. With no project it makes `.llm-orc` in the current directory; with a `~/.llm-orc`, every folder under home without its own is in that project. `--global` writes to the global config. A copy asks before it overwrites a file.

#### Library Source Configuration

llm-orc reads the library from your machine. It takes the first of:

1. `LLM_ORC_LIBRARY_PATH`, when it is a directory. It is used as it is, even without `ensembles/`.
2. `llm-orchestra-library/` in the project's root, or in the current directory when there is no project.
3. `llm-orchestra-library/` next to llm-orc's own `src/`, in a source checkout.

The last two count only when their `ensembles/` holds something, so the empty folder a clone without `--recurse-submodules` leaves is skipped. First-start setup runs before a project is known, so for the second it looks in the current directory.

This rule is for the `llm-orc library` commands, the MCP library tools and first-start setup. Runs and `llm-orc list-ensembles` find the library another way, described under [Library Path Configuration](#library-path-configuration).

```bash
export LLM_ORC_LIBRARY_PATH=/path/to/llm-orchestra-library
llm-orc library browse code-analysis
```

With no library, all four commands say where they looked and exit 1. To get one, clone [llm-orchestra-library](https://github.com/mrilikecoding/llm-orchestra-library) and set `LLM_ORC_LIBRARY_PATH` to it. `LLM_ORC_LIBRARY_SOURCE` has no effect on where the library is found. With no library and `LLM_ORC_LIBRARY_SOURCE=remote` set, the message also says `remote` is ignored.

### Contributing to the Library

The library is a separate repository at [github.com/mrilikecoding/llm-orchestra-library](https://github.com/mrilikecoding/llm-orchestra-library). To add or improve content:

1. Create and test your ensemble locally using `llm-orc` or the MCP tools
2. Copy the finished YAML into your local library clone under the appropriate category
3. Open a pull request against the library repository

The MCP `library_copy` tool copies **from** the library **to** your project. `promote_ensemble` with `destination: "library"` and `dry_run: false` goes the other way: it writes the ensemble, and by default the profiles it needs that are missing there, into the library folder on your machine. Nothing is pushed, so contributing back still goes through a PR.


## Configuration

### Model Profiles

Model profiles simplify ensemble configuration by providing named shortcuts for complete agent configurations including model, provider, system prompts, timeouts, and generation parameters:

```yaml
# In ~/.config/llm-orc/config.yaml or .llm-orc/config.yaml
model_profiles:
  free-local:
    model: qwen3-8b
    provider: llama-server
    hf_repo: unsloth/Qwen3-8B-GGUF:Q4_K_M   # GGUF the router fetches on first load
    cost_per_token: 0.0
    system_prompt: "You are a helpful assistant that provides concise, accurate responses for local development and testing."
    timeout_seconds: 30
    temperature: 0.7
    max_tokens: 500
    options:              # Provider-specific parameters
      num_ctx: 4096       # per-model context in the router preset
      think: false        # thinking off for interactive latency
      top_k: 40

  default-claude:
    model: claude-sonnet-4-20250514
    provider: anthropic-api
    system_prompt: "You are an expert assistant that provides high-quality, detailed analysis and solutions."
    timeout_seconds: 60
    temperature: 0.5
    max_tokens: 2000

  high-context:
    model: claude-3-5-sonnet-20241022
    provider: anthropic-api
    cost_per_token: 3.0e-06
    system_prompt: "You are an expert assistant capable of handling complex, multi-faceted problems with detailed analysis."
    timeout_seconds: 120

  small:
    model: claude-3-haiku-20240307
    provider: anthropic-api
    cost_per_token: 1.0e-06
    system_prompt: "You are a quick, efficient assistant that provides concise and accurate responses."
    timeout_seconds: 30

  openai-local:
    model: my-model
    provider: openai-compatible       # Any OpenAI-compatible server
    base_url: http://localhost:8000/v1   # vLLM, LM Studio, a remote llama-server, etc.
    cost_per_token: 0.0
    timeout_seconds: 30
```

**Profile Benefits:**
- **Complete Agent Configuration**: Includes model, provider, system prompts, timeout settings, and generation parameters
- **Simplified Configuration**: Use `model_profile: default-claude` instead of explicit model + provider + system_prompt + timeout
- **Consistency**: Same profile names work across all ensembles with consistent behavior
- **Cost Tracking**: Built-in cost information for budgeting
- **Generation Control**: Set `temperature`, `max_tokens`, and provider-specific `options` per profile
- **Flexibility**: Local profiles override global ones, explicit agent configs override profile defaults

**Usage in Ensembles:**
```yaml
agents:
  - name: bulk-analyzer
    model_profile: free-local     # Complete config: model, provider, prompt, timeout
  - name: expert-reviewer
    model_profile: default-claude # High-quality config with appropriate timeout
  - name: document-processor
    model_profile: high-context   # Large context processing with extended timeout
    system_prompt: "Custom prompt override"  # Overrides profile default
```

**Override Behavior:**
Explicit agent configuration takes precedence over model profile defaults:
```yaml
agents:
  - name: custom-agent
    model_profile: free-local
    system_prompt: "Custom prompt"  # Overrides profile system_prompt
    timeout_seconds: 60            # Overrides profile timeout_seconds
    temperature: 0.1               # Overrides profile temperature
    max_tokens: 200                # Overrides profile max_tokens
    options:                       # Merged with profile options (agent wins)
      num_ctx: 8192
```

### Ensemble Configuration
Ensemble configurations support:

- **Model profiles** for simplified, consistent model selection
- **Agent specialization** with role-specific prompts
- **Generation parameters** (`temperature`, `max_tokens`, `options`) per profile or per agent
- **Agent dependencies** using `depends_on` for sophisticated orchestration
- **Dependency validation** with automatic cycle detection and missing dependency checks
- **Timeout management** per agent with performance configuration
- **Mixed model strategies** combining local and cloud models
- **Output formatting** (text, JSON) for integration
- **Streaming execution** with real-time progress updates

#### Agent Dependencies

The new dependency-based architecture allows agents to depend on other agents, enabling sophisticated orchestration patterns:

```yaml
agents:
  # Independent agents execute in parallel
  - name: security-reviewer
    model_profile: free-local
    system_prompt: "Focus on security vulnerabilities..."

  - name: performance-reviewer  
    model_profile: free-local
    system_prompt: "Focus on performance issues..."

  # Dependent agent waits for dependencies to complete
  - name: senior-reviewer
    model_profile: default-claude
    depends_on: [security-reviewer, performance-reviewer]
    system_prompt: "Synthesize the security and performance analysis..."
```

**Benefits:**
- **Flexible orchestration**: Create complex dependency graphs beyond simple coordinator patterns
- **Parallel execution**: Independent agents run concurrently for better performance
- **Automatic validation**: Circular dependencies and missing dependencies are detected at load time
- **Better maintainability**: Clear, explicit dependencies instead of implicit coordinator relationships

#### Fan-Out (Parallel Map-Reduce)

Agents with `fan_out: true` automatically expand into N parallel instances when their upstream dependency produces an array result. This enables map-reduce style parallel processing:

```yaml
agents:
  # "Map" step: split input into chunks
  - name: chunker
    script: scripts/chunker.py
    # Returns: {"success": true, "data": ["chunk1", "chunk2", "chunk3"]}

  # "Reduce" step: process each chunk in parallel
  - name: processor
    model_profile: default-local
    depends_on: [chunker]
    fan_out: true
    system_prompt: "Analyze this text chunk..."

  # Synthesis: combine all results
  - name: synthesizer
    model_profile: default-local
    depends_on: [processor]
    system_prompt: "Synthesize the analysis results..."
```

**How it works:**

1. `chunker` runs and returns a JSON array (direct array or `{"data": [...]}` format)
2. `processor` is expanded into `processor[0]`, `processor[1]`, `processor[2]` — one per array element
3. All instances execute in parallel, each receiving their chunk plus metadata (`chunk_index`, `total_chunks`, `base_input`)
4. Results are gathered back under the original `processor` name as an ordered array
5. `synthesizer` receives the combined results and can reference them normally

**Configuration requirements:**

- `fan_out: true` requires a `depends_on` field (validated at load time)
- The upstream agent must produce a non-empty array result
- Downstream agents reference the original name — fan-out is transparent to them

**Result format for gathered fan-out agents:**

```json
{
  "response": ["result_0", "result_1", null],
  "status": "partial",
  "fan_out": true,
  "instances": [
    {"index": 0, "status": "success"},
    {"index": 1, "status": "success"},
    {"index": 2, "status": "failed", "error": "timeout"}
  ]
}
```

Status is `"success"` (all instances passed), `"partial"` (some failed), or `"failed"` (all failed). Partial results are preserved — the ensemble continues with whatever succeeded.

#### Ensemble Agents (Composable Ensembles)

Agents can reference and execute other ensembles, enabling hierarchical composition:

```yaml
# child ensemble: topic-analysis.yaml
name: topic-analysis
agents:
  - name: analyst
    model_profile: local-qwen3-1.7b
    system_prompt: "Analyze the given topic in 2-3 sentences."

# parent ensemble
agents:
  - name: classifier
    script: scripts/classifier.py

  - name: topic-analyst
    ensemble: topic-analysis          # references child ensemble
    depends_on: [classifier]

  - name: synthesizer
    model_profile: default-claude
    depends_on: [topic-analyst]
```

**How it works:**

1. The `ensemble` field identifies which ensemble to execute (resolved by name from `.llm-orc/ensembles/`)
2. The child ensemble runs as a self-contained execution with its own phases and agents
3. Child executors share immutable infrastructure (config, credentials, model factory) but isolate mutable state
4. Nesting depth is limited (default: 5) to prevent unbounded recursion
5. Cross-ensemble cycles are detected at load time

#### Input Key Routing

Agents can select a specific key from upstream JSON output using `input_key`, enabling routing patterns where a classifier produces keyed output and downstream agents each consume their slice:

```yaml
agents:
  # Classifier produces: {"pdfs": ["a.pdf", "b.pdf"], "audio": ["c.mp3"]}
  - name: classifier
    script: scripts/classifier.py

  # Selects only the "pdfs" array from classifier output
  - name: pdf-processor
    ensemble: pdf-pipeline
    depends_on: [classifier]
    input_key: pdfs
    fan_out: true

  # Selects only the "audio" array
  - name: audio-processor
    ensemble: audio-pipeline
    depends_on: [classifier]
    input_key: audio
    fan_out: true

  - name: synthesizer
    model_profile: default-claude
    depends_on: [pdf-processor, audio-processor]
```

**Behavior:**

- `input_key` selects `output[key]` from the first entry in `depends_on`
- If the key is missing or the upstream output is not JSON/dict, the agent receives a runtime error
- Without `input_key`, the agent receives the full upstream output (backward compatible)
- Composes naturally with `fan_out`: `input_key` selects the array, `fan_out` expands per item
- Works with all agent types: LLM, script, and ensemble

### Configuration Status Checking

LLM Orchestra provides visual status checking to quickly see which configurations are ready to use:

```bash
# Check all configurations with visual indicators
llm-orc config check
```

**Visual Indicators:**
- 🟢 **Ready to use** - Profile/provider is properly configured and available
- 🟥 **Needs setup** - Profile references unavailable provider or missing authentication

**Provider Availability Detection:**
- **Authenticated providers** - Checks for valid API credentials
- **llama-server router** - Asks `LLAMA_SERVER_URL` (default localhost:8080) what it serves
- **Configuration validation** - Verifies model profiles reference available providers

**Example Output:**
```
Configuration Status Legend:
🟢 Ready to use    🟥 Needs setup

=== Global Configuration Status ===
📁 Model Profiles:
🟢 local-free (qwen3-8b via llama-server)
🟢 quality (claude-sonnet-4 via anthropic-api)  
🟥 high-context (claude-3-5-sonnet via anthropic-api)

🌐 Available Providers: anthropic-api, llama-server

=== Local Configuration Status: My Project ===
📁 Model Profiles:
🟢 security-auditor (qwen3-8b via llama-server)
🟢 senior-reviewer (claude-sonnet-4 via anthropic-api)
```

### Configuration Reset Commands

LLM Orchestra provides safe configuration reset with backup and selective retention options:

```bash
# Reset global configuration (safe defaults)
llm-orc config reset-global        # Creates backup, preserves authentication

# Reset local configuration (safe defaults)  
llm-orc config reset-local         # Creates backup, preserves ensembles

# Advanced reset options
llm-orc config reset-global --no-backup --reset-auth           # Complete global reset
llm-orc config reset-local --reset-ensembles --no-backup       # Complete local reset
llm-orc config reset-local --project-name "My Project"         # Set project name
```

**Safety Features:**
- **Automatic backups** - Creates timestamped `.backup` directories by default
- **Authentication preservation** - Keeps API keys and credentials safe by default
- **Ensemble retention** - Preserves local ensembles by default
- **Confirmation prompts** - Prevents accidental data loss

**Available Options:**

*Global Reset:*
- `--backup/--no-backup` - Create backup before reset (default: backup)
- `--preserve-auth/--reset-auth` - Keep authentication (default: preserve)

*Local Reset:*
- `--backup/--no-backup` - Create backup before reset (default: backup)
- `--preserve-ensembles/--reset-ensembles` - Keep ensembles (default: preserve)
- `--project-name` - Set project name (defaults to directory name)

### Configuration Hierarchy
LLM Orchestra follows a configuration hierarchy:

1. **Local project configuration** (`.llm-orc/` in current directory)
2. **Global user configuration** (`~/.config/llm-orc/`)
3. **Command-line options** (highest priority)

### Remotes

Named remotes live in the global `config.yaml` only; a project's
`config.yaml` is never read for them, so a checked-in file cannot point a
run at a host you did not configure.

```yaml
remotes:
  mini:
    url: https://llm-orc.example.net
```

`--remote` takes a name from this map or a URL (`http` or `https`, with a
host, no query or fragment). `llm-orc remotes` lists the map with a live
health probe of each entry (`--output-format json` for the rows). The MCP
tools `list_remotes`, `check_ensemble_runnable(ensemble_name, remote=...)`
and `invoke(ensemble_name, remote=...)` are the same three steps for an
agent, on the stdio server (`llm-orc mcp serve`).

### Script Files Block

A script lists the files it needs beside it, in the form PEP 723 reserves
for tools. Nothing is inferred from imports.

```python
# /// llm-orc
# files = ["_helpers.py"]
# ///
```

Preflight reports a listed file that is missing as `missing_script`, and
`invoke --remote` ships the listed files with the script. Full rules in
[docs/serving.md](serving.md), "A script's files block".

### Library Path Configuration

Primitive scripts ship in the installed `llm_orc.primitives` package: a script agent naming `primitives/...` finds them there, and the script list shows them as `packaged`, with no library and no environment variable. `llm-orc init` does not copy anything from `llm-orchestra-library/`.

Ensemble lookup (runs, `llm-orc list-ensembles`, and the MCP tools `list_ensembles`, `check_ensemble_runnable` and `validate_ensemble`) and promotion do not use the rule under [Library Source Configuration](#library-source-configuration). They use `LLM_ORC_LIBRARY_PATH` when set, else `llm-orchestra-library/` in the project's root, or in the current directory with no project. So when the library tools read the copy next to llm-orc's own `src/`, or fall past an `LLM_ORC_LIBRARY_PATH` that is not a directory, these do not find its ensembles until you copy them. Runs look for library scripts only in an `llm-orchestra-library/` in the project's folder, or in the current directory with no project (a `/v1` turn looks from the serving root instead): not at `LLM_ORC_LIBRARY_PATH`. Runs do not read library model profiles.

```bash
export LLM_ORC_LIBRARY_PATH="/path/to/your/custom-library"
```

### XDG Base Directory Support
Configurations follow the XDG Base Directory specification:
- Global config: `~/.config/llm-orc/` (or `$XDG_CONFIG_HOME/llm-orc/`)
- Automatic migration from old `~/.llm-orc/` location

