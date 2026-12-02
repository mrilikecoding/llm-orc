"""Resource reading handler for MCP server."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from llm_orc.core.config.config_manager import ConfigurationManager
from llm_orc.core.config.ensemble_config import EnsembleLoader
from llm_orc.core.config.state import ARTIFACTS_DIRNAME, resolve_state_dir
from llm_orc.mcp.project_context import ProjectContext
from llm_orc.services.handlers.bundle_store import (
    BUNDLE_SOURCE,
    BundleError,
    BundleStore,
)
from llm_orc.services.handlers.scope import refuse_link, resolve_names_in_dir


def _serialize_agent(agent: Any) -> dict[str, Any]:
    """Serialize an AgentConfig (or dict) to a JSON-safe dict.

    Preserves all agent type properties: model_profile, ensemble, script,
    parameters, depends_on, input_key, fan_out, when,
    on_dependency_failure, system_prompt, output_format, timeout_seconds,
    input_scope, and others.
    """
    if isinstance(agent, dict):
        return dict(agent)

    result: dict[str, Any] = {}
    fields = (
        "name",
        "model_profile",
        "ensemble",
        "script",
        "parameters",
        "depends_on",
        "input_key",
        "fan_out",
        "when",
        "on_dependency_failure",
        "system_prompt",
        "output_format",
        "timeout_seconds",
        "input_scope",
        "temperature",
        "max_tokens",
        "options",
        "response_format",
        "fallback_model_profile",
        "model",
        "provider",
        "loop",
        "dispatch",
        "client",
        "command",
        "args",
    )
    for attr in fields:
        val = getattr(agent, attr, None)
        if val is not None:
            if attr == "loop" and hasattr(val, "model_dump"):
                result[attr] = val.model_dump()
            else:
                result[attr] = val
    # Always include name, model_profile, and depends_on for backward
    # compatibility with the JSON API contract.
    if "name" not in result and hasattr(agent, "name"):
        result["name"] = agent.name
    if "model_profile" not in result:
        result["model_profile"] = getattr(agent, "model_profile", None)
    if "depends_on" not in result:
        result["depends_on"] = getattr(agent, "depends_on", None) or []
    return result


class ResourceHandler:
    """Handles resource reading operations for ensembles, profiles, artifacts."""

    def __init__(
        self,
        config_manager: ConfigurationManager,
        ensemble_loader: EnsembleLoader,
        bundle_store: BundleStore | None = None,
    ) -> None:
        """Initialize with configuration manager and ensemble loader."""
        self._config_manager = config_manager
        self._ensemble_loader = ensemble_loader
        self._bundles = bundle_store or BundleStore(
            lambda: self._config_manager.global_config_dir
        )

    def set_project_context(self, ctx: ProjectContext) -> None:
        """Update handler to use new project context."""
        self._config_manager = ctx.config_manager

    async def read_resource(self, uri: str) -> Any:
        """Read an MCP resource by URI.

        Args:
            uri: Resource URI (e.g., llm-orc://ensembles)

        Returns:
            Resource content.

        Raises:
            ValueError: If resource not found.
        """
        if not uri.startswith("llm-orc://"):
            raise ValueError(f"Invalid URI scheme: {uri}")

        path = uri[len("llm-orc://") :]
        parts = path.split("/")

        if parts[0] == "ensembles":
            return await self.read_ensembles()
        elif parts[0] == "ensemble" and len(parts) > 1:
            return await self.read_ensemble(parts[1])
        elif parts[0] == "artifacts" and len(parts) > 1:
            return await self.read_artifacts(parts[1])
        elif parts[0] == "artifact" and len(parts) > 2:
            return await self.read_artifact(parts[1], parts[2])
        elif parts[0] == "metrics" and len(parts) > 1:
            return await self.read_metrics(parts[1])
        elif parts[0] == "profiles":
            return await self.read_profiles()
        else:
            raise ValueError(f"Resource not found: {uri}")

    async def read_ensembles(self) -> list[dict[str, Any]]:
        """Read all ensembles.

        Returns:
            List of ensemble metadata.
        """
        ensembles: list[dict[str, Any]] = []
        ensemble_dirs = self._config_manager.get_ensembles_dirs()

        for ensemble_dir in ensemble_dirs:
            if not Path(ensemble_dir).exists():
                continue

            source = self.determine_source(ensemble_dir)

            ensemble_dir_path = Path(ensemble_dir)
            for yaml_file in ensemble_dir_path.glob("**/*.yaml"):
                try:
                    config = self._ensemble_loader.load_from_file(str(yaml_file))
                    if config:
                        relative_path = str(yaml_file.relative_to(ensemble_dir_path))
                        ensembles.append(
                            {
                                "name": config.name,
                                "source": source,
                                "relative_path": relative_path,
                                "agent_count": len(config.agents),
                                "description": config.description,
                            }
                        )
                except Exception:
                    continue

        return [*ensembles, *self._bundle_entries()]

    def _bundle_entries(self) -> list[dict[str, Any]]:
        """Each readable bundle as a root with source ``bundle``."""
        entries: list[dict[str, Any]] = []
        for name in self._bundles.names():
            try:
                stored = self._bundles.read(name)
            except BundleError:
                continue
            if stored is None:
                continue
            root = stored["ensemble"]
            entries.append(
                {
                    "name": name,
                    "source": BUNDLE_SOURCE,
                    "relative_path": f"bundles/{name}.json",
                    "agent_count": len(root.get("agents", [])),
                    "description": root.get("description", ""),
                }
            )
        return entries

    def determine_source(self, ensemble_dir: Path) -> str:
        """The tier an ensemble directory belongs to.

        Returns:
            ``'local'``, ``'library'``, ``'global'`` or ``'packaged'``;
            a directory outside every tier reports ``'global'`` as before.
        """
        tier = self._config_manager.classify_tier(Path(ensemble_dir))
        return "global" if tier == "unknown" else tier

    async def read_ensemble(self, name: str) -> dict[str, Any]:
        """Read specific ensemble configuration.

        Args:
            name: Ensemble name.

        Returns:
            Ensemble configuration.

        Raises:
            ValueError: If ensemble not found.
        """
        ensemble_dirs = self._config_manager.get_ensembles_dirs()

        for ensemble_dir in ensemble_dirs:
            config = self._ensemble_loader.find_ensemble(str(ensemble_dir), name)
            if config:
                agents_list = [_serialize_agent(agent) for agent in config.agents]
                return {
                    "name": config.name,
                    "description": config.description,
                    "agents": agents_list,
                }

        bundle = self._bundle_root(name)
        if bundle is not None:
            return bundle

        raise ValueError(f"Ensemble not found: {name}")

    def _bundle_root(self, name: str) -> dict[str, Any] | None:
        """The root of the bundle ``name`` with source ``bundle``, as the
        listing shows it; None when no readable bundle holds it."""
        try:
            stored = self._bundles.read(name)
        except BundleError:
            return None
        if stored is None:
            return None
        root = stored["ensemble"]
        return {
            "name": name,
            "description": root.get("description", ""),
            "agents": [_serialize_agent(a) for a in root.get("agents", [])],
            "source": BUNDLE_SOURCE,
        }

    async def read_artifacts(self, ensemble_name: str) -> list[dict[str, Any]]:
        """Read artifacts for an ensemble.

        Args:
            ensemble_name: Name of the ensemble.

        Returns:
            List of artifact metadata.
        """
        artifacts: list[dict[str, Any]] = []
        artifacts_dir = resolve_names_in_dir(
            self.get_artifacts_dir(), ensemble_name, label="Artifact"
        )

        refuse_link(artifacts_dir, "Artifact")
        if not artifacts_dir.exists():
            return []

        for artifact_dir in artifacts_dir.iterdir():
            if not artifact_dir.is_dir() or artifact_dir.is_symlink():
                continue

            execution_file = artifact_dir / "execution.json"
            if not execution_file.exists():
                continue

            try:
                artifact_data = json.loads(execution_file.read_text())
                metadata = artifact_data.get("metadata", {})
                artifacts.append(
                    {
                        "id": artifact_dir.name,
                        "timestamp": metadata.get("started_at"),
                        "status": artifact_data.get("status"),
                        "duration": metadata.get("duration"),
                        "agent_count": metadata.get("agents_used"),
                    }
                )
            except Exception:
                continue

        return artifacts

    async def read_artifact(
        self, ensemble_name: str, artifact_id: str
    ) -> dict[str, Any]:
        """Read specific artifact.

        Args:
            ensemble_name: Name of the ensemble.
            artifact_id: Artifact ID (timestamp directory name).

        Returns:
            Artifact data.

        Raises:
            ValueError: If artifact not found.
        """
        base = self.get_artifacts_dir()
        artifact_dir = resolve_names_in_dir(
            base, ensemble_name, artifact_id, label="Artifact"
        )
        refuse_link(artifact_dir.parent, "Artifact")
        if not artifact_dir.resolve().is_relative_to(base.resolve()):
            raise ValueError("Artifact name is not allowed: it is a link out")
        execution_file = artifact_dir / "execution.json"

        if not execution_file.exists():
            raise ValueError(f"Artifact not found: {ensemble_name}/{artifact_id}")

        result: dict[str, Any] = json.loads(execution_file.read_text())
        return result

    async def read_metrics(self, ensemble_name: str) -> dict[str, Any]:
        """Read metrics for an ensemble.

        Args:
            ensemble_name: Name of the ensemble.

        Returns:
            Aggregated metrics.
        """
        artifacts = await self.read_artifacts(ensemble_name)

        if not artifacts:
            return {
                "success_rate": 0.0,
                "avg_cost": 0.0,
                "avg_duration": 0.0,
                "total_executions": 0,
            }

        success_count = sum(1 for a in artifacts if a.get("status") == "success")

        def parse_duration(dur: str | float | None) -> float:
            if dur is None:
                return 0.0
            if isinstance(dur, int | float):
                return float(dur)
            if isinstance(dur, str) and dur.endswith("s"):
                try:
                    return float(dur[:-1])
                except ValueError:
                    return 0.0
            return 0.0

        total_duration = sum(parse_duration(a.get("duration")) for a in artifacts)

        return {
            "success_rate": (success_count / len(artifacts) if artifacts else 0.0),
            "avg_cost": 0.0,
            "avg_duration": (total_duration / len(artifacts) if artifacts else 0.0),
            "total_executions": len(artifacts),
        }

    async def read_profiles(self) -> list[dict[str, Any]]:
        """Read model profiles.

        Returns:
            List of model profile configurations.
        """
        profiles: list[dict[str, Any]] = []
        model_profiles = self._config_manager.get_model_profiles()

        for name, config in model_profiles.items():
            profiles.append(
                {
                    "name": name,
                    "provider": config.get("provider", "unknown"),
                    "model": config.get("model", "unknown"),
                }
            )

        return profiles

    def get_artifacts_dir(self) -> Path:
        """Get artifacts directory path.

        Returns:
            Path to artifacts directory.
        """
        global_config_path = Path(self._config_manager.global_config_dir)
        if global_config_path.name == "artifacts" and global_config_path.exists():
            return global_config_path

        return (
            resolve_state_dir(self._config_manager.local_config_dir) / ARTIFACTS_DIRNAME
        )
