"""Help documentation handler for MCP server."""

from typing import Any


class HelpHandler:
    """Builds help documentation for MCP server onboarding."""

    def get_help_documentation(self) -> dict[str, Any]:
        """Build help documentation."""
        return {
            "overview": (
                "llm-orc orchestrates multi-agent LLM ensembles. "
                "Use these tools to discover, run, and manage ensembles."
            ),
            "directory_structure": self._get_directory_structure_help(),
            "schemas": self._get_schema_help(),
            "tools": self._get_tools_help(),
            "remotes": self._get_remotes_help(),
            "workflows": self._get_workflow_help(),
        }

    def _get_directory_structure_help(self) -> dict[str, Any]:
        """Get directory structure documentation."""
        return {
            "local": {
                "path": ".llm-orc/",
                "description": ("Project-specific configuration (highest priority)"),
                "subdirs": {
                    "ensembles/": "Project ensembles (YAML files)",
                    "profiles/": "Model profiles",
                    "scripts/": (
                        "Scripts, named as an ensemble writes them in script:, "
                        "with folders and ending (cat/who.py)"
                    ),
                    "artifacts/": ("Execution results (auto-generated)"),
                },
            },
            "global": {
                "path": "~/.config/llm-orc/",
                "description": "User-wide configuration",
                "subdirs": {
                    "ensembles/": "Global ensembles",
                    "profiles/": "Global model profiles",
                    "credentials.yaml": "API keys (encrypted)",
                },
            },
            "priority": "Local config overrides global config",
        }

    def _get_schema_help(self) -> dict[str, Any]:
        """Get YAML schema documentation."""
        return {
            "ensemble": {
                "description": "Multi-agent workflow definition",
                "required_fields": ["name", "agents"],
                "example": {
                    "name": "code-review",
                    "description": "Multi-perspective code review",
                    "agents": [
                        {
                            "name": "security-reviewer",
                            "model_profile": "local-qwen3-8b",
                            "system_prompt": ("Focus on security issues..."),
                        },
                        {
                            "name": "synthesizer",
                            "model_profile": "local-qwen3-8b",
                            "depends_on": ["security-reviewer"],
                            "system_prompt": ("Synthesize the analysis..."),
                        },
                    ],
                },
            },
            "profile": {
                "description": "Model configuration shortcut",
                "required_fields": ["provider", "model"],
                "example": {
                    "name": "local-qwen3-8b",
                    "provider": "llama-server",
                    "model": "qwen3-8b",
                    "hf_repo": "unsloth/Qwen3-8B-GGUF:Q4_K_M",
                    "system_prompt": ("You are a helpful assistant."),
                    "timeout_seconds": 60,
                },
                "providers": [
                    "llama-server",
                    "anthropic-api",
                    "google-gemini",
                    "openai-compatible",
                ],
                "optional_fields": [
                    "system_prompt",
                    "timeout_seconds",
                    "temperature",
                    "max_tokens",
                    "cost_per_token",
                    "options",
                    "base_url",
                    "hf_repo",
                ],
            },
            "agent": {
                "description": "Agent within an ensemble",
                "required_fields": ["name", "model_profile"],
                "optional_fields": [
                    "system_prompt",
                    "depends_on",
                    "output_format",
                    "timeout_seconds",
                    "options",
                    "response_format",
                ],
            },
        }

    def _get_tools_help(self) -> dict[str, str]:
        """Get tool category documentation."""
        return {
            "context_management": (
                "set_project - Set active project directory for all operations"
            ),
            "core_execution": (
                "invoke, list_ensembles, validate_ensemble, update_ensemble"
            ),
            "provider_discovery": (
                "get_provider_status (check available models; verify=true asks "
                "each cloud provider whether its stored key works), "
                "check_ensemble_runnable (verify ensemble can run)"
            ),
            "remotes": (
                "list_remotes (the stdio server only); check_ensemble_runnable "
                "and invoke take remote"
            ),
            "ensemble_crud": "create_ensemble, delete_ensemble",
            "profile_crud": (
                "list_profiles, create_profile, update_profile, delete_profile"
            ),
            "script_management": (
                "list_scripts, get_script, test_script, create_script, "
                "delete_script; a script's name is what an ensemble writes in "
                "script:, with its folders and its ending, such as cat/who.py"
            ),
            "library": ("library_browse, library_copy, library_search, library_info"),
            "artifacts": (
                "list_artifacts, list_artifact_runs, read_artifact, "
                "analyze_execution, delete_artifact, cleanup_artifacts"
            ),
        }

    def _get_remotes_help(self) -> dict[str, Any]:
        """Get documentation for running an ensemble on another serve."""
        return {
            "what": (
                "A remote is another llm-orc serve that can run an ensemble "
                "shipped from here. Name remotes in the global config.yaml "
                "(~/.config/llm-orc/config.yaml); a project config is not "
                "read. Remote tools and flags exist on the stdio server "
                "(llm-orc mcp serve); a mounted serve does not relay."
            ),
            "config": "remotes:\n  remote-host:\n    url: https://llm-orc.remote.example",
            "steps": [
                "1. List: list_remotes (CLI: llm-orc remotes) shows each "
                "remote with a live health probe",
                "2. Preflight: check_ensemble_runnable with remote (CLI: "
                "llm-orc invoke NAME --remote remote-host --preflight) says "
                "what the remote lacks and runs nothing; answer a "
                "missing_profile with bind or with_profiles",
                "3. Run: invoke with remote (CLI: llm-orc invoke NAME "
                "--remote remote-host)",
            ],
        }

    def _get_workflow_help(self) -> dict[str, list[str]]:
        """Get common workflow documentation."""
        return {
            "start_session": [
                "1. set_project - Point to project directory (optional)",
                "2. get_provider_status - See available models",
                "3. list_ensembles - Find available ensembles",
            ],
            "discover_and_run": [
                "1. set_project - Set project context (if not done)",
                "2. list_ensembles - Find available ensembles",
                "3. check_ensemble_runnable - Verify it can run",
                "4. invoke - Execute the ensemble",
            ],
            "adapt_from_library": [
                "1. set_project - Set target project",
                "2. library_search - Find relevant ensembles",
                "3. library_copy - Copy to local project",
                "4. update_ensemble - Adapt for local models",
                "5. invoke - Run the adapted ensemble",
            ],
            "create_new_ensemble": [
                "1. set_project - Set project context",
                "2. list_profiles - See available model profiles",
                "3. create_ensemble - Create with agents",
                "4. validate_ensemble - Check configuration",
                "5. invoke - Test execution",
            ],
        }
