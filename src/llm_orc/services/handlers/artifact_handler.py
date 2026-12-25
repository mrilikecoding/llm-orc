"""Artifact management handler for MCP server."""

import json
import shutil
import time
from pathlib import Path
from typing import Any

from llm_orc.core.config.config_manager import ConfigurationManager
from llm_orc.core.config.state import ARTIFACTS_DIRNAME, resolve_state_dir
from llm_orc.core.execution.artifact_manager import RECORD_FILENAME, ArtifactManager
from llm_orc.mcp.project_context import ProjectContext
from llm_orc.services.handlers.scope import NotFoundInScopeError, resolve_unlinked


def _is_real_dir(path: Path) -> bool:
    """A directory that is not a link: a walk never follows a link out."""
    return path.is_dir() and not path.is_symlink()


def split_id(artifact_id: str) -> tuple[str, str]:
    """A run's id at its last slash: the ensemble's name and the run.

    Raises:
        NotFoundInScopeError: when it has no slash, so names no run.
    """
    name, slash, run = artifact_id.rstrip("/").rpartition("/")
    if not slash:
        raise NotFoundInScopeError(f"Artifact not found: {artifact_id}")
    return name, run


class ArtifactHandler:
    """Manages execution artifact operations."""

    def __init__(
        self,
        project_path: Path | None = None,
        config_manager: ConfigurationManager | None = None,
    ) -> None:
        """Initialize with optional project path and configuration manager."""
        self._project_path = project_path
        self._config_manager = config_manager

    def set_project_context(self, ctx: ProjectContext) -> None:
        """Update handler to use new project context."""
        self._project_path = ctx.project_path
        self._config_manager = ctx.config_manager

    async def read_artifacts(self, ensemble_name: str) -> list[dict[str, Any]]:
        """The rows of one ensemble's runs, newest first; none is an empty
        list."""
        rows: list[dict[str, Any]] = []
        name, run_ids = self._runs(ensemble_name)
        for run in run_ids:
            try:
                data = json.loads(self._record_path(name, run).read_text())
                metadata = data.get("metadata", {})
                rows.append(
                    {
                        "id": run,
                        "timestamp": metadata.get("started_at"),
                        "status": data.get("status"),
                        "duration": metadata.get("duration"),
                        "agent_count": metadata.get("agents_used"),
                    }
                )
            except Exception:
                continue
        return rows

    async def read_artifact(
        self, ensemble_name: str, artifact_id: str
    ) -> dict[str, Any]:
        """One run's saved record.

        Raises:
            ValueError: If the name is refused or there is no such run.
        """
        self._folder(f"{ensemble_name}/{artifact_id}")
        execution_file = self._record_path(ensemble_name, artifact_id)

        if not execution_file.is_file():
            raise ValueError(f"Artifact not found: {ensemble_name}/{artifact_id}")

        result: dict[str, Any] = json.loads(execution_file.read_text())
        return result

    def artifacts_dir(self) -> Path:
        """The artifacts directory, through the state rule (#196)."""
        local: Path | None
        if self._config_manager is not None:
            local = self._config_manager.local_config_dir
        elif (
            self._project_path is not None
            and (self._project_path / ".llm-orc").is_dir()
        ):
            local = self._project_path / ".llm-orc"
        else:
            local = None
        return resolve_state_dir(local) / ARTIFACTS_DIRNAME

    def manager(self) -> ArtifactManager:
        """The manager of this project's artifacts directory."""
        return ArtifactManager(artifacts_dir=self.artifacts_dir())

    def _folder(self, name: str) -> Path:
        """The folder a caller's name or id stands for, refused when it could
        be another."""
        return resolve_unlinked(self.artifacts_dir(), name, label="Artifact")

    def _runs(self, ensemble_name: str) -> tuple[str, list[str]]:
        """The name without a trailing slash, and its run ids, newest first."""
        name = ensemble_name.rstrip("/")
        self._folder(name)
        runs, _ = self.manager().folder_contents(name)
        return name, sorted(runs, reverse=True)

    def _record_path(self, ensemble_name: str, run: str) -> Path:
        return self.artifacts_dir() / ensemble_name / run / RECORD_FILENAME

    async def analyze_execution(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Analyze an execution artifact.

        Args:
            arguments: Tool arguments including artifact_id.

        Returns:
            Analysis result.
        """
        artifact_id = arguments.get("artifact_id")

        if not artifact_id:
            raise ValueError("artifact_id is required")

        parts = artifact_id.split("/")
        if len(parts) != 2:
            raise ValueError(f"Invalid artifact_id format: {artifact_id}")

        ensemble_name, aid = parts
        artifact = await self.read_artifact(ensemble_name, aid)

        results = artifact.get("results", {})
        success_count = sum(1 for r in results.values() if r.get("status") == "success")

        return {
            "analysis": {
                "total_agents": len(results),
                "successful_agents": success_count,
                "failed_agents": len(results) - success_count,
            },
            "metrics": {
                "agent_success_rate": (
                    success_count / len(results) if results else 0.0
                ),
                "cost": artifact.get("cost", 0),
                "duration": artifact.get("duration", 0),
            },
        }

    def get_artifacts_dir(self) -> Path:
        """Get artifacts directory path.

        Returns:
            Path to artifacts directory.
        """
        assert self._config_manager is not None
        global_config_path = Path(self._config_manager.global_config_dir)
        if global_config_path.name == "artifacts" and global_config_path.exists():
            return global_config_path

        return (
            resolve_state_dir(self._config_manager.local_config_dir) / ARTIFACTS_DIRNAME
        )

    async def delete_artifact(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Delete an artifact."""
        artifact_id = arguments.get("artifact_id")
        confirm = arguments.get("confirm", False)

        if not artifact_id:
            raise ValueError("artifact_id is required")
        if not confirm:
            raise ValueError("Confirmation required to delete artifact")

        ensemble_name, run = split_id(artifact_id)
        artifact_dir = self._folder(f"{ensemble_name}/{run}")
        if not self.manager().is_run(f"{ensemble_name}/{run}"):
            raise NotFoundInScopeError(f"Artifact '{artifact_id}' not found")

        shutil.rmtree(artifact_dir)

        return {"deleted": True, "artifact_id": artifact_id}

    async def cleanup_artifacts(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Cleanup old artifacts."""
        ensemble_name = arguments.get("ensemble_name")
        older_than_days = arguments.get("older_than_days", 30)
        dry_run = arguments.get("dry_run", True)

        artifacts_base = self.artifacts_dir()
        cutoff_time = time.time() - (older_than_days * 24 * 60 * 60)

        ensemble_dirs = self._get_ensemble_artifact_dirs(artifacts_base, ensemble_name)
        would_delete, deleted = self._process_old_artifacts(
            ensemble_dirs, cutoff_time, dry_run
        )

        if dry_run:
            return {
                "dry_run": True,
                "would_delete": would_delete,
                "count": len(would_delete),
            }
        return {
            "dry_run": False,
            "deleted": deleted,
            "count": len(deleted),
        }

    def _get_ensemble_artifact_dirs(
        self,
        artifacts_base: Path,
        ensemble_name: str | None,
    ) -> list[Path]:
        """Get list of ensemble artifact directories to check."""
        if ensemble_name:
            return [self._folder(ensemble_name.rstrip("/"))]
        if artifacts_base.exists():
            return [d for d in artifacts_base.iterdir() if _is_real_dir(d)]
        return []

    def _process_old_artifacts(
        self,
        ensemble_dirs: list[Path],
        cutoff_time: float,
        dry_run: bool,
    ) -> tuple[list[str], list[str]]:
        """Process and optionally delete old artifacts."""
        would_delete: list[str] = []
        deleted: list[str] = []

        for ensemble_dir in ensemble_dirs:
            if not ensemble_dir.exists():
                continue

            for artifact_dir in ensemble_dir.iterdir():
                if not _is_real_dir(artifact_dir):
                    continue

                mtime = artifact_dir.stat().st_mtime
                if mtime < cutoff_time:
                    artifact_id = f"{ensemble_dir.name}/{artifact_dir.name}"
                    would_delete.append(artifact_id)

                    if not dry_run:
                        shutil.rmtree(artifact_dir)
                        deleted.append(artifact_id)

        return would_delete, deleted
