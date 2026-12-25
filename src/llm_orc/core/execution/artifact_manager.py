"""Artifact manager for saving ensemble execution results."""

import datetime
import json
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from llm_orc.schemas.script_agent import ScriptAgentOutput

RECORD_FILENAME = "execution.json"
# A run's folder as ``save_execution_results`` names it, a regular expression.
RUN_TIMESTAMP = r"\d{8}-\d{6}-\d{3}"


class ArtifactManager:
    """Manages saving execution results to structured artifact directories."""

    def __init__(
        self, base_dir: Path | str = ".", *, artifacts_dir: Path | None = None
    ) -> None:
        """Initialize artifact manager.

        Args:
            base_dir: Legacy root; artifacts default to
                ``base_dir/.llm-orc/artifacts``.
            artifacts_dir: The artifacts directory itself. Production
                callers pass ``resolve_state_dir(...) / "artifacts"`` (#196)
                so a serve with no project writes to the state dir, never
                under cwd or the packaged tier.
        """
        self.base_dir = Path(base_dir) if isinstance(base_dir, str) else base_dir
        self.artifacts_dir = (
            artifacts_dir
            if artifacts_dir is not None
            else self.base_dir / ".llm-orc" / "artifacts"
        )

    def save_execution_results(
        self,
        ensemble_name: str,
        results: dict[str, Any],
        timestamp: str | None = None,
        relative_path: str | None = None,
    ) -> Path:
        """Save execution results to artifacts directory.

        Args:
            ensemble_name: Name of the ensemble
            results: Execution results dictionary
            timestamp: Optional timestamp string (generated if None)
            relative_path: Optional relative path for mirrored directory structure

        Returns:
            Path to the created artifact directory

        Raises:
            ValueError: If ensemble_name is invalid
            PermissionError: If directory creation fails
            TypeError: If results cannot be serialized to JSON
        """
        # Validate ensemble name
        if not ensemble_name or "\0" in ensemble_name or "\n" in ensemble_name:
            raise ValueError(f"Invalid ensemble name: {ensemble_name!r}")

        # Generate timestamp if not provided
        if timestamp is None:
            timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]

        # Create directory structure
        artifacts_dir = self.artifacts_dir

        # Use mirrored directory structure if relative_path is provided
        if relative_path:
            ensemble_dir = artifacts_dir / relative_path / ensemble_name
        else:
            ensemble_dir = artifacts_dir / ensemble_name

        timestamped_dir = ensemble_dir / timestamp

        # Create directories (parents=True, exist_ok=True for concurrency)
        try:
            timestamped_dir.mkdir(parents=True, exist_ok=True)
        except PermissionError as e:
            raise PermissionError(
                "Permission denied creating artifact directory"
            ) from e

        # Save execution.json
        json_file = timestamped_dir / RECORD_FILENAME
        try:
            with json_file.open("w") as f:
                json.dump(results, f, indent=2)
        except TypeError as e:
            raise TypeError("Results cannot be serialized to JSON") from e

        # Generate and save execution.md
        md_file = timestamped_dir / "execution.md"
        markdown_content = self._generate_markdown_report(results)
        md_file.write_text(markdown_content)

        # Update latest symlink
        self._update_latest_symlink(ensemble_dir, timestamped_dir)

        return timestamped_dir

    def _generate_markdown_report(self, results: dict[str, Any]) -> str:
        """Generate markdown report from execution results.

        Args:
            results: Execution results dictionary

        Returns:
            Formatted markdown string
        """
        lines = ["# Ensemble Execution Report", ""]

        # Add basic info
        lines.extend(self._add_basic_info(results))

        # Add fan-out summary if present
        metadata = results.get("metadata", {})
        if "fan_out" in metadata:
            lines.extend(self._add_fan_out_summary(metadata["fan_out"]))

        # Add agent results
        if "agents" in results and results["agents"]:
            lines.extend(["## Agent Results", ""])
            lines.extend(self._add_agent_results(results["agents"]))

        # Add fan-out agent results if present
        if "results" in results:
            lines.extend(self._add_fan_out_results(results["results"]))

        return "\n".join(lines)

    def _add_basic_info(self, results: dict[str, Any]) -> list[str]:
        """Add basic execution info to markdown lines."""
        lines: list[str] = []

        if "ensemble_name" in results:
            lines.extend([f"**Ensemble:** {results['ensemble_name']}", ""])

        if "timestamp" in results:
            lines.extend([f"**Executed:** {results['timestamp']}", ""])

        if "input" in results:
            lines.extend([f"**Input:** {results['input']}", ""])

        # Add duration info
        if "total_duration_ms" in results:
            duration_str = self._format_duration(results["total_duration_ms"])
            lines.extend([f"**Total Duration:** {duration_str}", ""])

        return lines

    def _add_agent_results(self, agents: list[dict[str, Any]]) -> list[str]:
        """Add agent results to markdown lines."""
        lines: list[str] = []

        for agent in agents:
            agent_name = agent.get("name", "Unknown")
            status = agent.get("status", "unknown")

            lines.append(f"### {agent_name}")
            lines.append(f"**Status:** {status}")

            if status == "completed" and "result" in agent:
                lines.extend(["", "**Output:**", "```", agent["result"], "```"])
            elif status == "failed" and "error" in agent:
                lines.extend(["", "**Error:**", "```", agent["error"], "```"])

            if "duration_ms" in agent:
                duration_str = self._format_duration(agent["duration_ms"])
                lines.append(f"**Duration:** {duration_str}")

            lines.append("")  # Empty line between agents

        return lines

    def _format_duration(self, duration_ms: int) -> str:
        """Format duration in milliseconds to human readable string."""
        if duration_ms >= 1000:
            return f"{duration_ms / 1000:.1f}s"
        return f"{duration_ms}ms"

    def _add_fan_out_summary(self, fan_out_stats: dict[str, Any]) -> list[str]:
        """Add fan-out execution summary to markdown lines."""
        lines: list[str] = ["## Fan-Out Execution Summary", ""]

        for agent_name, stats in fan_out_stats.items():
            total = stats.get("total_instances", 0)
            successful = stats.get("successful_instances", 0)
            failed = stats.get("failed_instances", 0)

            lines.append(f"**{agent_name}**: {successful}/{total} successful")
            if failed > 0:
                lines.append(f"  - {failed} failed")
            lines.append("")

        return lines

    def _add_fan_out_results(self, results: dict[str, Any]) -> list[str]:
        """Add fan-out agent results to markdown lines."""
        lines: list[str] = []
        has_fan_out = False

        for agent_name, result in results.items():
            if not isinstance(result, dict) or not result.get("fan_out"):
                continue

            if not has_fan_out:
                lines.extend(["## Fan-Out Agent Results", ""])
                has_fan_out = True

            status = result.get("status", "unknown")
            instances = result.get("instances", [])

            lines.append(f"### {agent_name}")
            lines.append(f"**Status:** {status}")

            # Count successes
            success_count = sum(
                1 for inst in instances if inst.get("status") == "success"
            )
            lines.append(f"**Instances:** {success_count}/{len(instances)} successful")

            # Show failed instances with errors
            failed_instances = [
                inst for inst in instances if inst.get("status") == "failed"
            ]
            if failed_instances:
                lines.extend(["", "**Failed Instances:**"])
                for inst in failed_instances:
                    idx = inst.get("index", "?")
                    error = inst.get("error", "Unknown error")
                    lines.append(f"- [{idx}]: {error}")

            lines.append("")

        return lines

    def _update_latest_symlink(self, ensemble_dir: Path, target_dir: Path) -> None:
        """Update the latest symlink to point to the newest execution.

        Args:
            ensemble_dir: Directory containing ensemble executions
            target_dir: Target directory to point to
        """
        latest_link = ensemble_dir / "latest"

        # Remove existing symlink if it exists
        if latest_link.exists() or latest_link.is_symlink():
            latest_link.unlink()

        # Create new symlink (use relative path for portability)
        relative_target = target_dir.name
        latest_link.symlink_to(relative_target)

    def list_ensembles(self) -> list[dict[str, Any]]:
        """Each ensemble with a saved run, by its name with its folders."""
        ensembles = [
            {
                "name": name,
                "latest_execution": max(runs),
                "executions_count": len(runs),
            }
            for name, runs, _ in self.walk()
            if runs
        ]
        return sorted(ensembles, key=lambda x: str(x["name"]))

    def walk(self) -> Iterator[tuple[str, list[str], list[str]]]:
        """Each folder below the artifacts directory that can hold runs: its
        name, then ``folder_contents``. A run's folder is not walked into."""
        pending = [""]
        while pending:
            name = pending.pop()
            runs, others = self.folder_contents(name)
            if name:
                yield name, runs, others
            pending.extend(f"{name}/{other}" if name else other for other in others)

    def folder_contents(self, name: str) -> tuple[list[str], list[str]]:
        """The run folders (those holding a record) and the other folders
        directly in ``name``. A link is neither."""
        runs: list[str] = []
        others: list[str] = []
        try:
            with os.scandir(self.artifacts_dir / name) as entries:
                for entry in entries:
                    if not entry.is_dir(follow_symlinks=False):
                        continue
                    record = os.path.join(entry.path, RECORD_FILENAME)
                    (runs if os.path.isfile(record) else others).append(entry.name)
        except OSError:
            return [], []
        return runs, others

    def is_run(self, run_id: str) -> bool:
        """Whether ``run_id`` is a run's folder: one holding a record, or a
        half-saved one, named by its timestamp with no folder in it."""
        folder = self.artifacts_dir / run_id
        if (folder / RECORD_FILENAME).is_file():
            return True
        return (
            re.fullmatch(RUN_TIMESTAMP, folder.name) is not None
            and folder.is_dir()
            and self.folder_contents(run_id) == ([], [])
        )

    def get_latest_results(
        self, ensemble_name: str, relative_path: str | None = None
    ) -> dict[str, Any] | None:
        """Get the latest execution results for an ensemble.

        Args:
            ensemble_name: Name of the ensemble
            relative_path: Optional relative path for mirrored directory structure

        Returns:
            Latest execution results or None if not found
        """
        artifacts_dir = self.artifacts_dir

        # Use mirrored directory structure if relative_path is provided
        if relative_path:
            ensemble_dir = artifacts_dir / relative_path / ensemble_name
        else:
            ensemble_dir = artifacts_dir / ensemble_name

        latest_link = ensemble_dir / "latest"

        if not latest_link.exists():
            return None

        # Read the execution.json file
        execution_json = latest_link / "execution.json"
        if not execution_json.exists():
            return None

        try:
            with execution_json.open("r") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
                return None
        except (OSError, json.JSONDecodeError):
            return None

    def get_execution_results(
        self, ensemble_name: str, timestamp: str, relative_path: str | None = None
    ) -> dict[str, Any] | None:
        """Get specific execution results by timestamp.

        Args:
            ensemble_name: Name of the ensemble
            timestamp: Execution timestamp
            relative_path: Optional relative path for mirrored directory structure

        Returns:
            Execution results or None if not found
        """
        artifacts_dir = self.artifacts_dir

        # Use mirrored directory structure if relative_path is provided
        if relative_path:
            execution_dir = artifacts_dir / relative_path / ensemble_name / timestamp
        else:
            execution_dir = artifacts_dir / ensemble_name / timestamp

        if not execution_dir.exists():
            return None

        execution_json = execution_dir / "execution.json"
        if not execution_json.exists():
            return None

        try:
            with execution_json.open("r") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
                return None
        except (OSError, json.JSONDecodeError):
            return None

    def validate_script_output(
        self, script_output: ScriptAgentOutput
    ) -> ScriptAgentOutput:
        """Validate script output conforms to ScriptAgentOutput schema.

        Args:
            script_output: Script output to validate

        Returns:
            Validated script output

        Raises:
            ValueError: If validation fails
        """
        if not isinstance(script_output, ScriptAgentOutput):
            raise ValueError("script_output must be a ScriptAgentOutput instance")

        # Validate required fields are present
        if script_output.success is None:
            raise ValueError("ScriptAgentOutput.success field is required")

        # Validate agent_requests if present
        if script_output.agent_requests:
            for request in script_output.agent_requests:
                if not hasattr(request, "target_agent_type"):
                    raise ValueError("AgentRequest must have target_agent_type")
                if not hasattr(request, "parameters"):
                    raise ValueError("AgentRequest must have parameters")

        return script_output
