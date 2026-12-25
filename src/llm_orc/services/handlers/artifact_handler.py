"""Saved runs: listing, reading, analysis, delete and cleanup."""

import datetime
import json
import shutil
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from llm_orc.core.config.config_manager import ConfigurationManager
from llm_orc.core.config.state import ARTIFACTS_DIRNAME, resolve_state_dir
from llm_orc.core.execution.artifact_manager import (
    RECORD_FILENAME,
    ArtifactManager,
    run_id_time,
)
from llm_orc.mcp.project_context import ProjectContext
from llm_orc.services.handlers.scope import NotFoundInScopeError, resolve_unlinked


def split_id(artifact_id: str) -> tuple[str, str]:
    """A run's id at its last slash: the ensemble's name and the run.

    Raises:
        NotFoundInScopeError: when it has no slash, so names no run.
    """
    name, slash, run = artifact_id.rstrip("/").rpartition("/")
    if not slash:
        raise NotFoundInScopeError(f"Artifact not found: {artifact_id}")
    return name, run


def _load(record: Path) -> dict[str, Any] | None:
    """A saved record, or ``None`` when it is damaged: not readable as a JSON
    object. A record that is not there raises."""
    try:
        data = json.loads(record.read_text())
    except (FileNotFoundError, NotADirectoryError):
        raise
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _started(record: dict[str, Any], run: str) -> str | None:
    """When the run started, as ISO with its zone; for a record that holds
    only ``timestamp``, the time it was saved. A time saved without a zone is
    local, and so is the one in the run's id."""
    metadata = _mapping(record.get("metadata"))
    sources: tuple[tuple[Callable[[Any], datetime.datetime], Any], ...] = (
        (datetime.datetime.fromtimestamp, metadata.get("started_at")),
        (datetime.datetime.fromisoformat, record.get("timestamp")),
        (run_id_time, run),
    )
    for read, saved in sources:
        try:
            return read(saved).astimezone().isoformat()
        except (TypeError, ValueError, OverflowError, OSError):
            continue
    return None


def _agent(name: Any, saved: Any) -> dict[str, Any]:
    """An agent's name, status, and its result or its error."""
    if not isinstance(saved, dict):
        return {"name": name, "status": None, "result": saved}
    agent = {"name": name, "status": saved.get("status")}
    if saved.get("error") is not None:
        agent["error"] = saved["error"]
    if agent["status"] != "failed" or "error" not in agent:
        agent["result"] = saved.get("response")
    return agent


def _agents(record: dict[str, Any]) -> list[dict[str, Any]]:
    results = record.get("results")
    if isinstance(results, dict):
        return [_agent(name, saved) for name, saved in results.items()]
    listed = record.get("agents")
    return [
        _agent(saved.get("name"), {**saved, "response": saved.get("result")})
        for saved in (listed if isinstance(listed, list) else [])
        if isinstance(saved, dict)
    ]


def _seen(name: str, run: str, record: dict[str, Any]) -> dict[str, Any]:
    """A saved record as a caller sees it: nothing taken away, and five things
    filled in the same way for both shapes a run is saved in."""
    metadata = _mapping(record.get("metadata"))
    return {
        **record,
        "id": run,
        "artifact_id": f"{name}/{run}",
        "timestamp": _started(record, run),
        "duration": metadata.get("duration", record.get("duration")),
        "agents": _agents(record),
    }


def _row(name: str, run: str, record: dict[str, Any] | None) -> dict[str, Any]:
    """One run in a list; ``record`` is ``None`` when it is damaged."""
    seen = _seen(name, run, record or {})
    return {
        "id": run,
        "artifact_id": seen["artifact_id"],
        "timestamp": seen["timestamp"],
        "status": "unreadable" if record is None else record.get("status"),
        "duration": seen["duration"],
        "agent_count": _mapping(seen.get("metadata")).get("agents_used"),
    }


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

    async def list_artifacts(self) -> dict[str, Any]:
        """The ensembles with saved runs."""
        return {"ensembles": self.manager().list_ensembles()}

    async def list_artifact_runs(self, ensemble_name: str) -> dict[str, Any]:
        """One ensemble's runs, newest first.

        Raises:
            NotFoundInScopeError: when it has none.
            ValueError: when the name is refused.
        """
        if not ensemble_name:
            raise ValueError("ensemble_name is required")
        rows = await self.read_artifacts(ensemble_name)
        if not rows:
            raise NotFoundInScopeError(f"No saved runs of '{ensemble_name}'")
        return {"runs": rows}

    async def open_artifact(self, artifact_id: str) -> dict[str, Any]:
        """``read_artifact`` by a run's whole id."""
        if not artifact_id:
            raise ValueError("artifact_id is required")
        return await self.read_artifact(*split_id(artifact_id))

    async def show_artifact(
        self, name_or_id: str, execution: str | None = None
    ) -> dict[str, Any]:
        """The run ``execution`` of an ensemble, or else the run saved under
        exactly what was typed, or else the newest of the ensemble so named."""
        name = name_or_id.rstrip("/")
        if execution:
            return await self.open_artifact(f"{name}/{execution}")
        self._folder(name)
        if (self.artifacts_dir() / name / RECORD_FILENAME).is_file():
            return await self.open_artifact(name)
        return await self.open_artifact(f"{name}/latest")

    async def read_artifacts(self, ensemble_name: str) -> list[dict[str, Any]]:
        """The rows of one ensemble's runs, newest first; none is an empty
        list. A damaged record's row says ``unreadable``."""
        name, run_ids = self._runs(ensemble_name)
        return [_row(name, run, record) for run, record in self._records(name, run_ids)]

    async def read_artifact(
        self, ensemble_name: str, artifact_id: str
    ) -> dict[str, Any]:
        """One run as a caller sees it. ``latest`` for the run means the
        newest one that can be read.

        Raises:
            NotFoundInScopeError: when there is no such run.
            ValueError: when the name is refused or the record is damaged.
        """
        name = ensemble_name.rstrip("/")
        run, record = self._saved_record(name, artifact_id)
        return _seen(name, run, record)

    def _saved_record(self, name: str, run: str) -> tuple[str, dict[str, Any]]:
        """A run's id in its folder and its record as it was saved."""
        if run == "latest":
            return self._newest(name)
        self._folder(f"{name}/{run}")
        try:
            record = _load(self._record_path(name, run))
        except (FileNotFoundError, NotADirectoryError) as e:
            raise NotFoundInScopeError(f"Artifact not found: {name}/{run}") from e
        if record is None:
            raise ValueError(f"The record of {name}/{run} is damaged")
        return run, record

    def _newest(self, ensemble_name: str) -> tuple[str, dict[str, Any]]:
        name, run_ids = self._runs(ensemble_name)
        for run, record in self._records(name, run_ids):
            if record is not None:
                return run, record
        if not run_ids:
            raise NotFoundInScopeError(f"No saved runs of '{name}'")
        raise ValueError(f"Every saved record of '{name}' is damaged")

    def _records(
        self, name: str, run_ids: list[str]
    ) -> Iterator[tuple[str, dict[str, Any] | None]]:
        """Each run that has a record, and the record, ``None`` when damaged."""
        for run in run_ids:
            try:
                record = _load(self._record_path(name, run))
            except FileNotFoundError:
                continue
            yield run, record

    def artifacts_dir(self) -> Path:
        """The artifacts directory, through the state rule."""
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

        _, artifact = self._saved_record(*split_id(artifact_id))

        results = _mapping(artifact.get("results"))
        success_count = sum(
            1 for r in results.values() if _mapping(r).get("status") == "success"
        )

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
        """Delete the runs older than a number of days, half-saved ones too:
        one ensemble's own, or else everyone's."""
        ensemble_name = arguments.get("ensemble_name")
        older_than_days = arguments.get("older_than_days", 30)
        dry_run = arguments.get("dry_run", True)

        cutoff_time = time.time() - (older_than_days * 24 * 60 * 60)

        old: list[str] = []
        for run_id in self._removable_runs(ensemble_name):
            folder = self.artifacts_dir() / run_id
            if folder.stat().st_mtime < cutoff_time:
                old.append(run_id)
                if not dry_run:
                    shutil.rmtree(folder)

        if dry_run:
            return {"dry_run": True, "would_delete": old, "count": len(old)}
        return {"dry_run": False, "deleted": old, "count": len(old)}

    def _removable_runs(self, ensemble_name: str | None) -> Iterator[str]:
        """The id of every run that can be deleted, in one ensemble or all."""
        manager = self.manager()
        if ensemble_name:
            name = ensemble_name.rstrip("/")
            self._folder(name)
            folders = iter([(name, *manager.folder_contents(name))])
        else:
            folders = manager.walk()
        for name, runs, others in folders:
            half_saved = [o for o in others if manager.is_run(f"{name}/{o}")]
            yield from (f"{name}/{run}" for run in (*runs, *half_saved))
