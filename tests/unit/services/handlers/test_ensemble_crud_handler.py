"""Unit tests for EnsembleCrudHandler covering lines 134-167, 182-197, 250, 266."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml

from llm_orc.core.config.config_manager import (
    ConfigurationManager,
    resolve_global_config_dir,
)
from llm_orc.core.config.ensemble_config import EnsembleLoader
from llm_orc.services.handlers.ensemble_crud_handler import EnsembleCrudHandler

_MY_ENSEMBLE: dict[str, Any] = {
    "name": "my-ensemble",
    "description": "A test ensemble",
    "agents": [],
}
_AGENT_X: dict[str, Any] = {"name": "agent-x", "model_profile": "p"}


def _make_handler(
    ensemble_dirs: list[str] | None = None,
    find_ensemble_return: Any = None,
    read_artifact_return: dict[str, Any] | None = None,
    local_config_dir: Path | None = None,
) -> EnsembleCrudHandler:
    config_manager = MagicMock()
    config_manager.get_ensembles_dirs.return_value = ensemble_dirs or []
    config_manager.local_config_dir = local_config_dir

    ensemble_loader = MagicMock()

    async def _read_artifact(ensemble_name: str, aid: str) -> dict[str, Any]:
        return read_artifact_return or {}

    return EnsembleCrudHandler(
        config_manager=config_manager,
        ensemble_loader=ensemble_loader,
        find_ensemble_fn=lambda name: find_ensemble_return,
        read_artifact_fn=_read_artifact,
    )


class TestCreateEnsemble:
    """Tests for create_ensemble."""

    async def test_creates_ensemble_with_valid_agents(self, tmp_path: Path) -> None:
        """create_ensemble writes a loadable YAML file."""
        ensembles_dir = tmp_path / "ensembles"
        handler = _make_handler(
            ensemble_dirs=[str(ensembles_dir)], local_config_dir=tmp_path
        )

        result = await handler.create_ensemble(
            {
                "name": "my-ensemble",
                "description": "A test ensemble",
                "agents": [
                    {"name": "writer", "model_profile": "gpt-4"},
                    {"name": "ref", "ensemble": "other-ens"},
                ],
            }
        )

        assert result["created"] is True
        written_file = Path(result["path"])
        assert written_file.exists()
        loaded = yaml.safe_load(written_file.read_text())
        assert loaded["name"] == "my-ensemble"
        assert len(loaded["agents"]) == 2
        assert loaded["agents"][0]["model_profile"] == "gpt-4"
        assert loaded["agents"][1]["ensemble"] == "other-ens"
        # model_profile should not leak into ensemble agent
        assert "model_profile" not in loaded["agents"][1]

    async def test_normalizes_model_profile_null(self, tmp_path: Path) -> None:
        """Payload with model_profile: null alongside ensemble is normalized."""
        ensembles_dir = tmp_path / "ensembles"
        handler = _make_handler(
            ensemble_dirs=[str(ensembles_dir)], local_config_dir=tmp_path
        )

        result = await handler.create_ensemble(
            {
                "name": "composed",
                "description": "Test",
                "agents": [
                    {"name": "planner", "script": "echo '[]'"},
                    {
                        "name": "searcher",
                        "model_profile": None,
                        "ensemble": "web-searcher",
                        "input_key": "queries",
                        "fan_out": True,
                        "depends_on": ["planner"],
                    },
                ],
            }
        )

        assert result["created"] is True
        loaded = yaml.safe_load(Path(result["path"]).read_text())
        assert loaded["agents"][1]["ensemble"] == "web-searcher"
        assert "model_profile" not in loaded["agents"][1]

    async def test_creates_loop_ensemble(self, tmp_path: Path) -> None:
        """Loop agents are dumped as plain dicts, not Python objects."""
        ensembles_dir = tmp_path / "ensembles"
        handler = _make_handler(
            ensemble_dirs=[str(ensembles_dir)], local_config_dir=tmp_path
        )

        result = await handler.create_ensemble(
            {
                "name": "loop-ens",
                "description": "Test",
                "agents": [
                    {
                        "name": "looper",
                        "loop": {
                            "body": "body-ens",
                            "until": "${done}",
                            "max_iterations": 5,
                        },
                    }
                ],
            }
        )

        assert result["created"] is True
        loaded = yaml.safe_load(Path(result["path"]).read_text())
        assert loaded["agents"][0]["loop"]["body"] == "body-ens"
        assert loaded["agents"][0]["loop"]["max_iterations"] == 5
        # Must NOT contain a Python object tag
        raw = Path(result["path"]).read_text()
        assert "!!python/object" not in raw

    async def test_raises_when_name_missing(self) -> None:
        """create_ensemble raises ValueError when name is absent."""
        handler = _make_handler()

        with pytest.raises(ValueError, match="name is required"):
            await handler.create_ensemble({})

    async def test_raises_when_ensemble_exists(self, tmp_path: Path) -> None:
        """create_ensemble raises ValueError when ensemble already exists."""
        ensembles_dir = tmp_path / "ensembles"
        ensembles_dir.mkdir()
        (ensembles_dir / "existing.yaml").write_text("name: existing\n")
        handler = _make_handler(
            ensemble_dirs=[str(ensembles_dir)], local_config_dir=tmp_path
        )

        with pytest.raises(ValueError, match="Ensemble already exists: existing"):
            await handler.create_ensemble({"name": "existing"})


class TestCreateEnsembleRefusesWhatWillNotLoad:
    """create validates through the loader and writes nothing on refusal."""

    @pytest.mark.parametrize(
        ("agents", "reason"),
        [
            (
                [
                    {"name": "a", "script": "echo '{}'"},
                    {
                        "name": "n",
                        "script": "echo n",
                        "depends_on": ["a"],
                        "when": "${a.ok} or ${a.no}",
                    },
                ],
                "invalid predicate",
            ),
            (
                [
                    {"name": "a", "script": "echo a", "depends_on": ["b"]},
                    {"name": "b", "script": "echo b", "depends_on": ["a"]},
                ],
                "Circular dependency",
            ),
            (
                [{"name": "a", "script": "echo a", "depends_on": ["ghost"]}],
                "missing dependency",
            ),
        ],
    )
    async def test_refused_with_the_loader_message_and_nothing_written(
        self, tmp_path: Path, agents: list[dict[str, Any]], reason: str
    ) -> None:
        ensembles_dir = tmp_path / "ensembles"
        handler = _make_handler(
            ensemble_dirs=[str(ensembles_dir)], local_config_dir=tmp_path
        )

        with pytest.raises(ValueError, match=reason) as raised:
            await handler.create_ensemble({"name": "bad", "agents": agents})

        assert "'bad'" in str(raised.value)
        assert not (ensembles_dir / "bad.yaml").exists()
        assert not list(tmp_path.rglob("*.yaml"))


class TestUpdateEnsemble:
    """Tests for update_ensemble (lines 134-167)."""

    async def test_raises_when_ensemble_name_missing(self) -> None:
        """update_ensemble raises ValueError when ensemble_name is absent."""
        handler = _make_handler()

        with pytest.raises(ValueError, match="ensemble_name is required"):
            await handler.update_ensemble({})

    async def test_raises_when_ensemble_not_found(self, tmp_path: Path) -> None:
        """update_ensemble raises ValueError when no matching file exists."""
        handler = _make_handler(ensemble_dirs=[str(tmp_path)])

        with pytest.raises(ValueError, match="Ensemble not found: missing"):
            await handler.update_ensemble({"ensemble_name": "missing", "changes": {}})

    async def test_dry_run_returns_preview_without_modifying(
        self, tmp_path: Path
    ) -> None:
        """dry_run=True returns preview dict and leaves the file untouched."""
        ensembles_dir = tmp_path / "ensembles"
        ensembles_dir.mkdir()
        ensemble_file = ensembles_dir / "my-ensemble.yaml"
        ensemble_file.write_text(yaml.dump(_MY_ENSEMBLE))

        handler = _make_handler(
            ensemble_dirs=[str(ensembles_dir)], local_config_dir=tmp_path
        )
        changes: dict[str, Any] = {"add_agents": [_AGENT_X]}

        result = await handler.update_ensemble(
            {
                "ensemble_name": "my-ensemble",
                "changes": changes,
                "dry_run": True,
            }
        )

        assert result["modified"] is False
        assert result["backup_created"] is False
        assert result["preview"] == changes

    async def test_dry_run_true_by_default(self, tmp_path: Path) -> None:
        """dry_run defaults to True when omitted from arguments."""
        ensembles_dir = tmp_path / "ensembles"
        ensembles_dir.mkdir()
        (ensembles_dir / "my-ensemble.yaml").write_text(yaml.dump(_MY_ENSEMBLE))

        handler = _make_handler(
            ensemble_dirs=[str(ensembles_dir)], local_config_dir=tmp_path
        )

        result = await handler.update_ensemble({"ensemble_name": "my-ensemble"})

        assert result["modified"] is False

    async def test_applies_changes_when_not_dry_run(self, tmp_path: Path) -> None:
        """dry_run=False returns modified=True and includes changes_applied."""
        ensembles_dir = tmp_path / "ensembles"
        ensembles_dir.mkdir()
        ensemble_file = ensembles_dir / "my-ensemble.yaml"
        ensemble_file.write_text(yaml.dump(_MY_ENSEMBLE))

        handler = _make_handler(
            ensemble_dirs=[str(ensembles_dir)], local_config_dir=tmp_path
        )
        changes: dict[str, Any] = {"add_agents": [_AGENT_X]}

        result = await handler.update_ensemble(
            {
                "ensemble_name": "my-ensemble",
                "changes": changes,
                "dry_run": False,
                "backup": False,
            }
        )

        assert result["modified"] is True
        assert result["changes_applied"] == changes

    async def test_creates_backup_when_backup_true(self, tmp_path: Path) -> None:
        """backup=True writes a .yaml.bak file alongside the original."""
        ensembles_dir = tmp_path / "ensembles"
        ensembles_dir.mkdir()
        ensemble_file = ensembles_dir / "my-ensemble.yaml"
        original_content = yaml.dump(_MY_ENSEMBLE)
        ensemble_file.write_text(original_content)

        handler = _make_handler(
            ensemble_dirs=[str(ensembles_dir)], local_config_dir=tmp_path
        )

        result = await handler.update_ensemble(
            {
                "ensemble_name": "my-ensemble",
                "changes": {"add_agents": [_AGENT_X]},
                "dry_run": False,
                "backup": True,
            }
        )

        assert result["backup_created"] is True
        backup_file = ensembles_dir / "my-ensemble.yaml.bak"
        assert backup_file.exists()
        assert backup_file.read_text() == original_content

    async def test_no_backup_when_backup_false(self, tmp_path: Path) -> None:
        """backup=False leaves no .yaml.bak file."""
        ensembles_dir = tmp_path / "ensembles"
        ensembles_dir.mkdir()
        (ensembles_dir / "my-ensemble.yaml").write_text(yaml.dump(_MY_ENSEMBLE))

        handler = _make_handler(
            ensemble_dirs=[str(ensembles_dir)], local_config_dir=tmp_path
        )

        result = await handler.update_ensemble(
            {
                "ensemble_name": "my-ensemble",
                "changes": {"add_agents": [_AGENT_X]},
                "dry_run": False,
                "backup": False,
            }
        )

        assert result["backup_created"] is False
        backup_file = ensembles_dir / "my-ensemble.yaml.bak"
        assert not backup_file.exists()


class TestAnalyzeExecution:
    """Tests for analyze_execution (lines 182-197)."""

    async def test_raises_when_artifact_id_missing(self) -> None:
        """analyze_execution raises ValueError when artifact_id is absent."""
        handler = _make_handler()

        with pytest.raises(ValueError, match="artifact_id is required"):
            await handler.analyze_execution({})

    async def test_raises_for_invalid_artifact_id_format(self) -> None:
        """analyze_execution raises ValueError for IDs without exactly one slash."""
        handler = _make_handler()

        with pytest.raises(ValueError, match="Invalid artifact_id format"):
            await handler.analyze_execution({"artifact_id": "no-slash-here"})

    async def test_raises_for_too_many_slashes(self) -> None:
        """analyze_execution raises ValueError when ID has more than two parts."""
        handler = _make_handler()

        with pytest.raises(ValueError, match="Invalid artifact_id format"):
            await handler.analyze_execution({"artifact_id": "a/b/c"})

    async def test_returns_analysis_for_all_success(self) -> None:
        """analyze_execution counts successful agents correctly."""
        artifact: dict[str, Any] = {
            "results": {
                "agent-a": {"status": "success"},
                "agent-b": {"status": "success"},
            },
            "cost": 0.05,
            "duration": 10,
        }
        handler = _make_handler(read_artifact_return=artifact)

        result = await handler.analyze_execution({"artifact_id": "my-ensemble/abc123"})

        assert result["analysis"]["total_agents"] == 2
        assert result["analysis"]["successful_agents"] == 2
        assert result["analysis"]["failed_agents"] == 0
        assert result["metrics"]["agent_success_rate"] == 1.0
        assert result["metrics"]["cost"] == 0.05
        assert result["metrics"]["duration"] == 10

    async def test_returns_analysis_with_mixed_results(self) -> None:
        """analyze_execution reports failed agents when status != success."""
        artifact: dict[str, Any] = {
            "results": {
                "agent-a": {"status": "success"},
                "agent-b": {"status": "error"},
                "agent-c": {"status": "error"},
            },
        }
        handler = _make_handler(read_artifact_return=artifact)

        result = await handler.analyze_execution({"artifact_id": "ens/run1"})

        assert result["analysis"]["total_agents"] == 3
        assert result["analysis"]["successful_agents"] == 1
        assert result["analysis"]["failed_agents"] == 2
        assert result["metrics"]["agent_success_rate"] == pytest.approx(1 / 3)

    async def test_returns_zero_rate_for_empty_results(self) -> None:
        """analyze_execution returns 0.0 success rate when results dict is empty."""
        handler = _make_handler(read_artifact_return={"results": {}})

        result = await handler.analyze_execution({"artifact_id": "ens/run1"})

        assert result["analysis"]["total_agents"] == 0
        assert result["metrics"]["agent_success_rate"] == 0.0

    async def test_defaults_cost_and_duration_to_zero(self) -> None:
        """Returns 0 for cost/duration when absent."""
        artifact: dict[str, Any] = {
            "results": {"agent-a": {"status": "success"}},
        }
        handler = _make_handler(read_artifact_return=artifact)

        result = await handler.analyze_execution({"artifact_id": "ens/run1"})

        assert result["metrics"]["cost"] == 0
        assert result["metrics"]["duration"] == 0


class TestCopyFromTemplate:
    """Tests for _copy_from_template (lines 250, 266)."""

    def test_raises_when_template_not_found(self) -> None:
        """_copy_from_template raises ValueError when find_ensemble returns falsy."""
        handler = _make_handler(find_ensemble_return=None)

        with pytest.raises(ValueError, match="Template ensemble not found: ghost"):
            handler._copy_from_template("ghost", "some description")

    def test_copies_agents_from_dict_agents(self) -> None:
        """_copy_from_template copies dict agents directly (line 266 branch)."""
        template = MagicMock()
        template.description = "template desc"
        template.agents = [
            {"name": "agent-a", "model_profile": "gpt-4"},
            {"name": "agent-b", "type": "llm"},
        ]

        handler = _make_handler(find_ensemble_return=template)

        agents, description, count = handler._copy_from_template("tmpl", "")

        assert count == 2
        assert agents[0]["name"] == "agent-a"
        assert agents[1]["name"] == "agent-b"
        assert description == "template desc"

    def test_copies_agents_from_object_agents(self) -> None:
        """_copy_from_template converts object agents to dicts (line 268 branch)."""
        agent_obj = MagicMock()
        agent_obj.name = "agent-x"
        agent_obj.model_profile = "llama3"
        agent_obj.type = None
        agent_obj.script = None
        agent_obj.parameters = None
        agent_obj.depends_on = None
        agent_obj.system_prompt = "be helpful"
        agent_obj.cache = None
        agent_obj.fan_out = None

        template = MagicMock()
        template.description = "obj template"
        template.agents = [agent_obj]

        handler = _make_handler(find_ensemble_return=template)

        agents, description, count = handler._copy_from_template("tmpl", "override")

        assert count == 1
        assert agents[0]["model_profile"] == "llama3"
        assert agents[0]["system_prompt"] == "be helpful"
        assert description == "override"

    def test_copies_ensemble_agent_properties(self) -> None:
        """Object agents with ensemble, input_key, fan_out are preserved."""
        agent_obj = MagicMock()
        agent_obj.name = "searcher"
        agent_obj.model_profile = None
        agent_obj.ensemble = "web-searcher"
        agent_obj.script = None
        agent_obj.parameters = None
        agent_obj.depends_on = ["classifier"]
        agent_obj.system_prompt = None
        agent_obj.cache = None
        agent_obj.fan_out = True
        agent_obj.input_key = "queries"
        agent_obj.when = None
        agent_obj.timeout_seconds = None
        agent_obj.input_scope = None

        template = MagicMock()
        template.description = "composed"
        template.agents = [agent_obj]

        handler = _make_handler(find_ensemble_return=template)

        agents, _description, _count = handler._copy_from_template("tmpl", "")

        assert agents[0]["ensemble"] == "web-searcher"
        assert agents[0]["input_key"] == "queries"
        assert agents[0]["fan_out"] is True
        assert agents[0]["depends_on"] == ["classifier"]

    def test_preserves_on_dependency_failure(self) -> None:
        """A node marked on_dependency_failure: run round-trips through
        the ensemble CRUD copy path (fail-closed-composition, #200)."""
        from llm_orc.schemas.agent_config import ScriptAgentConfig

        agent = ScriptAgentConfig(
            name="shape",
            script="shape.py",
            depends_on=["seat"],
            on_dependency_failure="run",
        )
        template = MagicMock()
        template.description = "serving"
        template.agents = [agent]

        handler = _make_handler(find_ensemble_return=template)

        agents, _description, _count = handler._copy_from_template("tmpl", "")

        assert agents[0]["on_dependency_failure"] == "run"

    def test_copies_loop_agent_as_plain_dict(self) -> None:
        """Loop agents are dumped as plain dicts, not Python objects."""
        from llm_orc.schemas.agent_config import LoopAgentConfig, LoopSpec

        agent = LoopAgentConfig(
            name="looper",
            loop=LoopSpec(body="body-ens", until="${done}", max_iterations=5),
        )
        template = MagicMock()
        template.description = "loop template"
        template.agents = [agent]

        handler = _make_handler(find_ensemble_return=template)

        agents, _description, _count = handler._copy_from_template("tmpl", "")

        assert agents[0]["loop"]["body"] == "body-ens"
        assert agents[0]["loop"]["max_iterations"] == 5
        # Must be YAML-safe
        yaml_text = yaml.dump({"agents": agents})
        assert "!!python/object" not in yaml_text

    def test_description_falls_back_to_template_when_empty(self) -> None:
        """Uses template description when caller passes empty."""
        template = MagicMock()
        template.description = "from template"
        template.agents = []

        handler = _make_handler(find_ensemble_return=template)

        _, description, _ = handler._copy_from_template("tmpl", "")

        assert description == "from template"

    def test_caller_description_takes_priority(self) -> None:
        """_copy_from_template keeps caller description when non-empty."""
        template = MagicMock()
        template.description = "template desc"
        template.agents = []

        handler = _make_handler(find_ensemble_return=template)

        _, description, _ = handler._copy_from_template("tmpl", "my description")

        assert description == "my description"


def _real_handler(project: Path) -> EnsembleCrudHandler:
    config_manager = ConfigurationManager(project_dir=project, provision=False)

    async def _read_artifact(ensemble_name: str, aid: str) -> dict[str, Any]:
        return {}

    return EnsembleCrudHandler(
        config_manager=config_manager,
        ensemble_loader=MagicMock(),
        find_ensemble_fn=lambda name: None,
        read_artifact_fn=_read_artifact,
    )


_AGENTS = [{"name": "writer", "model_profile": "local-qwen3-8b"}]


class TestEnsembleScope:
    """Writes target one scope; a wrong scope names where the file lives."""

    async def test_global_scope_creates_under_global_dir_even_when_absent(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / ".llm-orc" / "ensembles").mkdir(parents=True)
        handler = _real_handler(tmp_path)
        global_ensembles = resolve_global_config_dir() / "ensembles"
        assert not global_ensembles.exists()

        result = await handler.create_ensemble(
            {"name": "remote-made", "agents": _AGENTS, "scope": "global"}
        )

        assert result["scope"] == "global"
        assert Path(result["path"]) == global_ensembles / "remote-made.yaml"
        assert (global_ensembles / "remote-made.yaml").exists()
        assert not (tmp_path / ".llm-orc" / "ensembles" / "remote-made.yaml").exists()

    async def test_default_scope_still_writes_project(self, tmp_path: Path) -> None:
        (tmp_path / ".llm-orc" / "ensembles").mkdir(parents=True)
        handler = _real_handler(tmp_path)

        result = await handler.create_ensemble({"name": "mine", "agents": _AGENTS})

        assert result["scope"] == "project"
        assert Path(result["path"]) == tmp_path / ".llm-orc" / "ensembles" / "mine.yaml"
        assert not (resolve_global_config_dir() / "ensembles" / "mine.yaml").exists()

    async def test_global_create_does_not_overwrite_project_twin(
        self, tmp_path: Path
    ) -> None:
        project_file = tmp_path / ".llm-orc" / "ensembles" / "twin.yaml"
        project_file.parent.mkdir(parents=True)
        project_file.write_text("name: twin\ndescription: project copy\nagents: []\n")
        handler = _real_handler(tmp_path)

        await handler.create_ensemble(
            {
                "name": "twin",
                "description": "global copy",
                "agents": _AGENTS,
                "scope": "global",
            }
        )

        assert yaml.safe_load(project_file.read_text())["description"] == "project copy"

    async def test_delete_with_wrong_scope_touches_nothing_and_names_tier(
        self, tmp_path: Path
    ) -> None:
        project_file = tmp_path / ".llm-orc" / "ensembles" / "keep.yaml"
        project_file.parent.mkdir(parents=True)
        project_file.write_text("name: keep\nagents: []\n")
        handler = _real_handler(tmp_path)

        with pytest.raises(ValueError, match=r"not in scope 'global'.*local tier"):
            await handler.delete_ensemble(
                {"ensemble_name": "keep", "confirm": True, "scope": "global"}
            )

        assert project_file.exists()

    async def test_delete_global_scope_removes_global_file(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / ".llm-orc" / "ensembles").mkdir(parents=True)
        global_file = resolve_global_config_dir() / "ensembles" / "gone.yaml"
        global_file.parent.mkdir(parents=True)
        global_file.write_text("name: gone\nagents: []\n")
        handler = _real_handler(tmp_path)

        result = await handler.delete_ensemble(
            {"ensemble_name": "gone", "confirm": True, "scope": "global"}
        )

        assert result["deleted"] is True
        assert not global_file.exists()

    async def test_update_with_wrong_scope_names_tier(self, tmp_path: Path) -> None:
        project_file = tmp_path / ".llm-orc" / "ensembles" / "upd.yaml"
        project_file.parent.mkdir(parents=True)
        project_file.write_text("name: upd\nagents: []\n")
        handler = _real_handler(tmp_path)

        with pytest.raises(ValueError, match=r"not in scope 'global'"):
            await handler.update_ensemble(
                {
                    "ensemble_name": "upd",
                    "changes": {},
                    "dry_run": False,
                    "scope": "global",
                }
            )

    async def test_bad_scope_writes_nothing(self, tmp_path: Path) -> None:
        (tmp_path / ".llm-orc" / "ensembles").mkdir(parents=True)
        handler = _real_handler(tmp_path)

        with pytest.raises(ValueError, match="scope must be one of"):
            await handler.create_ensemble(
                {"name": "nope", "agents": _AGENTS, "scope": "local"}
            )

        assert not list((tmp_path / ".llm-orc" / "ensembles").iterdir())

    async def test_omitted_scope_never_deletes_a_global_only_ensemble(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / ".llm-orc" / "ensembles").mkdir(parents=True)
        global_file = resolve_global_config_dir() / "ensembles" / "only-global.yaml"
        global_file.parent.mkdir(parents=True)
        global_file.write_text("name: only-global\nagents: []\n")
        handler = _real_handler(tmp_path)

        with pytest.raises(ValueError, match=r"not in scope 'project'.*global tier"):
            await handler.delete_ensemble(
                {"ensemble_name": "only-global", "confirm": True}
            )

        assert global_file.exists()

    async def test_project_scope_without_project_dir_errors_and_writes_nothing(
        self, tmp_path: Path
    ) -> None:
        # A global ensembles dir with unrelated content already exists, so
        # a fallback to "first search dir when nothing matches .llm-orc"
        # would otherwise find it and silently write the new ensemble there.
        global_ensembles = resolve_global_config_dir() / "ensembles"
        global_ensembles.mkdir(parents=True)
        (global_ensembles / "unrelated.yaml").write_text(
            "name: unrelated\nagents: []\n"
        )
        handler = _real_handler(tmp_path)  # no .llm-orc created

        with pytest.raises(ValueError, match=r"No project directory.*scope: global"):
            await handler.create_ensemble({"name": "orphan", "agents": _AGENTS})

        assert not (global_ensembles / "orphan.yaml").exists()

    async def test_omitted_scope_without_project_dir_never_deletes_global(
        self, tmp_path: Path
    ) -> None:
        global_file = resolve_global_config_dir() / "ensembles" / "only-global.yaml"
        global_file.parent.mkdir(parents=True)
        global_file.write_text("name: only-global\nagents: []\n")
        handler = _real_handler(tmp_path)  # no .llm-orc created

        with pytest.raises(ValueError, match=r"not in scope 'project'.*global tier"):
            await handler.delete_ensemble(
                {"ensemble_name": "only-global", "confirm": True}
            )

        assert global_file.exists()


_COMPOSED_ENSEMBLE = """\
name: composed
description: Has agents with the properties issue 200 reported stripped
agents:
  - name: splitter
    script: split.py
    parameters:
      size: 3
  - name: each
    ensemble: child-ens
    depends_on:
      - splitter
    fan_out: true
    input_key: items
  - name: summary
    model_profile: p1
    depends_on:
      - each
"""


def _write_ensemble(tmp_path: Path, text: str, name: str = "composed") -> Path:
    ensembles_dir = tmp_path / "ensembles"
    ensembles_dir.mkdir(exist_ok=True)
    path = ensembles_dir / f"{name}.yaml"
    path.write_text(text)
    return path


def _project_handler(tmp_path: Path) -> EnsembleCrudHandler:
    return _make_handler(
        ensemble_dirs=[str(tmp_path / "ensembles")], local_config_dir=tmp_path
    )


def _update_args(**overrides: Any) -> dict[str, Any]:
    args: dict[str, Any] = {
        "ensemble_name": "composed",
        "dry_run": False,
        "backup": False,
    }
    args.update(overrides)
    return args


class TestUpdateEnsembleWritesChanges:
    """A non-dry-run update that reports modified has changed the file."""

    async def test_add_agent_is_on_disk_and_loads(self, tmp_path: Path) -> None:
        path = _write_ensemble(tmp_path, _COMPOSED_ENSEMBLE)
        handler = _project_handler(tmp_path)

        result = await handler.update_ensemble(
            _update_args(
                changes={
                    "add_agents": [
                        {"name": "extra", "model_profile": "p2", "depends_on": ["each"]}
                    ]
                }
            )
        )

        assert result["modified"] is True
        loaded = EnsembleLoader().load_from_file(str(path))
        assert [a.name for a in loaded.agents] == [
            "splitter",
            "each",
            "summary",
            "extra",
        ]

    async def test_remove_agent_is_gone_from_disk(self, tmp_path: Path) -> None:
        path = _write_ensemble(tmp_path, _COMPOSED_ENSEMBLE)
        handler = _project_handler(tmp_path)

        result = await handler.update_ensemble(
            _update_args(changes={"remove_agents": ["summary"]})
        )

        assert result["modified"] is True
        loaded = EnsembleLoader().load_from_file(str(path))
        assert [a.name for a in loaded.agents] == ["splitter", "each"]

    async def test_unrelated_agent_properties_survive(self, tmp_path: Path) -> None:
        path = _write_ensemble(tmp_path, _COMPOSED_ENSEMBLE)
        before = yaml.safe_load(path.read_text())
        handler = _project_handler(tmp_path)

        await handler.update_ensemble(
            _update_args(changes={"remove_agents": ["summary"]})
        )

        after = yaml.safe_load(path.read_text())
        assert after["agents"] == before["agents"][:2]
        assert after["name"] == before["name"]
        assert after["description"] == before["description"]
        assert list(after) == list(before)

    async def test_no_op_change_reports_not_modified(self, tmp_path: Path) -> None:
        path = _write_ensemble(tmp_path, _COMPOSED_ENSEMBLE)
        handler = _project_handler(tmp_path)

        result = await handler.update_ensemble(
            _update_args(changes={"add_agents": []}, backup=True)
        )

        assert result["modified"] is False
        assert path.read_text() == _COMPOSED_ENSEMBLE
        assert not (path.parent / "composed.yaml.bak").exists()

    async def test_backup_holds_the_pre_change_content(self, tmp_path: Path) -> None:
        path = _write_ensemble(tmp_path, _COMPOSED_ENSEMBLE)
        handler = _project_handler(tmp_path)

        result = await handler.update_ensemble(
            _update_args(changes={"remove_agents": ["summary"]}, backup=True)
        )

        assert result["backup_created"] is True
        backup = path.parent / "composed.yaml.bak"
        assert backup.read_text() == _COMPOSED_ENSEMBLE
        assert "summary" not in path.read_text()


class TestUpdateEnsembleRefusals:
    """A refused update changes nothing on disk."""

    async def _assert_refused(
        self, tmp_path: Path, changes: dict[str, Any], match: str
    ) -> None:
        path = _write_ensemble(tmp_path, _COMPOSED_ENSEMBLE)
        handler = _project_handler(tmp_path)

        with pytest.raises(ValueError, match=match):
            await handler.update_ensemble(_update_args(changes=changes, backup=True))

        assert path.read_text() == _COMPOSED_ENSEMBLE
        assert not (path.parent / "composed.yaml.bak").exists()

    async def test_unknown_key_names_the_supported_keys(self, tmp_path: Path) -> None:
        await self._assert_refused(
            tmp_path,
            {"rename": "x"},
            r"Unsupported.*rename.*add_agents.*remove_agents",
        )

    async def test_removing_a_depended_on_agent_is_refused(
        self, tmp_path: Path
    ) -> None:
        await self._assert_refused(
            tmp_path, {"remove_agents": ["each"]}, "missing dependency"
        )

    async def test_removing_an_unknown_agent_is_refused(self, tmp_path: Path) -> None:
        await self._assert_refused(
            tmp_path, {"remove_agents": ["nope"]}, "no agent named 'nope'"
        )

    async def test_adding_a_duplicate_name_is_refused(self, tmp_path: Path) -> None:
        await self._assert_refused(
            tmp_path,
            {"add_agents": [{"name": "each", "model_profile": "p"}]},
            "already has an agent named 'each'",
        )

    async def test_invalid_result_is_refused(self, tmp_path: Path) -> None:
        await self._assert_refused(
            tmp_path,
            {"add_agents": [{"name": "bad", "bogus_field": 1}]},
            "invalid ensemble",
        )

    async def test_dry_run_refuses_the_same_way(self, tmp_path: Path) -> None:
        path = _write_ensemble(tmp_path, _COMPOSED_ENSEMBLE)
        handler = _project_handler(tmp_path)

        with pytest.raises(ValueError, match="Unsupported"):
            await handler.update_ensemble(
                _update_args(changes={"rename": "x"}, dry_run=True)
            )

        assert path.read_text() == _COMPOSED_ENSEMBLE


class TestUpdateEnsembleDryRun:
    async def test_dry_run_writes_nothing(self, tmp_path: Path) -> None:
        path = _write_ensemble(tmp_path, _COMPOSED_ENSEMBLE)
        handler = _project_handler(tmp_path)

        result = await handler.update_ensemble(
            _update_args(
                changes={"remove_agents": ["summary"]}, dry_run=True, backup=True
            )
        )

        assert result["modified"] is False
        assert result["backup_created"] is False
        assert path.read_text() == _COMPOSED_ENSEMBLE
        assert [p.name for p in path.parent.iterdir()] == ["composed.yaml"]


def _checkout_with_shape_link(tmp_path: Path) -> tuple[Path, Path]:
    """A project shaped like the checkout: a shape in a subdirectory and a
    top-level symlink to it. Returns (link, target)."""
    ensembles_dir = tmp_path / "ensembles"
    target = ensembles_dir / "agentic-serving" / "shape.yaml"
    target.parent.mkdir(parents=True)
    target.write_text(_COMPOSED_ENSEMBLE)
    link = ensembles_dir / "shape.yaml"
    link.symlink_to(Path("agentic-serving") / "shape.yaml")
    return link, target


class TestSymlinkedEnsemble:
    """A top-level symlink is managed by the project, not by CRUD (#106)."""

    async def test_delete_refuses_a_symlink_and_keeps_both(
        self, tmp_path: Path
    ) -> None:
        link, target = _checkout_with_shape_link(tmp_path)
        handler = _project_handler(tmp_path)

        with pytest.raises(ValueError, match=r"symlink.*agentic-serving.*managed"):
            await handler.delete_ensemble({"ensemble_name": "shape", "confirm": True})

        assert link.is_symlink()
        assert target.read_text() == _COMPOSED_ENSEMBLE

    @pytest.mark.parametrize("dry_run", [True, False])
    async def test_update_refuses_a_symlink_and_changes_nothing(
        self, tmp_path: Path, dry_run: bool
    ) -> None:
        link, target = _checkout_with_shape_link(tmp_path)
        handler = _project_handler(tmp_path)

        with pytest.raises(ValueError, match=r"symlink.*managed"):
            await handler.update_ensemble(
                {
                    "ensemble_name": "shape",
                    "changes": {"remove_agents": ["summary"]},
                    "dry_run": dry_run,
                    "backup": True,
                }
            )

        assert link.is_symlink()
        assert target.read_text() == _COMPOSED_ENSEMBLE
        assert sorted(p.name for p in target.parent.iterdir()) == ["shape.yaml"]
        assert sorted(p.name for p in link.parent.iterdir()) == [
            "agentic-serving",
            "shape.yaml",
        ]

    async def test_delete_still_removes_an_ordinary_ensemble(
        self, tmp_path: Path
    ) -> None:
        path = _write_ensemble(tmp_path, _COMPOSED_ENSEMBLE)
        handler = _project_handler(tmp_path)

        result = await handler.delete_ensemble(
            {"ensemble_name": "composed", "confirm": True}
        )

        assert result["deleted"] is True
        assert not path.exists()


class TestSymlinkRefusalNamesNoAbsolutePath:
    """The refusal reason carries no absolute server path."""

    def _absolute_link(self, tmp_path: Path) -> Path:
        elsewhere = tmp_path / "elsewhere" / "t.yaml"
        elsewhere.parent.mkdir()
        elsewhere.write_text(_COMPOSED_ENSEMBLE)
        ensembles_dir = tmp_path / "ensembles"
        ensembles_dir.mkdir()
        link = ensembles_dir / "abs.yaml"
        link.symlink_to(elsewhere)
        return link

    @pytest.mark.parametrize("dry_run", [True, False])
    async def test_update_message_has_no_absolute_path(
        self, tmp_path: Path, dry_run: bool
    ) -> None:
        self._absolute_link(tmp_path)
        handler = _project_handler(tmp_path)

        with pytest.raises(ValueError, match=r"'abs.yaml'.*symlink.*managed") as e:
            await handler.update_ensemble(
                {
                    "ensemble_name": "abs",
                    "changes": {"remove_agents": ["summary"]},
                    "dry_run": dry_run,
                }
            )

        assert str(tmp_path) not in str(e.value)

    async def test_delete_message_has_no_absolute_path(self, tmp_path: Path) -> None:
        link = self._absolute_link(tmp_path)
        handler = _project_handler(tmp_path)

        with pytest.raises(ValueError, match=r"'abs.yaml'.*symlink.*managed") as e:
            await handler.delete_ensemble({"ensemble_name": "abs", "confirm": True})

        assert str(tmp_path) not in str(e.value)
        assert link.is_symlink()

    async def test_relative_target_leaving_the_scope_is_not_shown(
        self, tmp_path: Path
    ) -> None:
        secret = tmp_path / "secret-dir" / "t.yaml"
        secret.parent.mkdir()
        secret.write_text(_COMPOSED_ENSEMBLE)
        ensembles_dir = tmp_path / "ensembles"
        ensembles_dir.mkdir()
        (ensembles_dir / "up.yaml").symlink_to(Path("..") / "secret-dir" / "t.yaml")
        handler = _project_handler(tmp_path)

        with pytest.raises(ValueError, match=r"symlink.*managed") as e:
            await handler.delete_ensemble({"ensemble_name": "up", "confirm": True})

        assert "secret-dir" not in str(e.value)


class TestUpdateEnsembleArgumentShapes:
    """Wrongly typed arguments are refused with a clear message, nothing
    written."""

    @pytest.mark.parametrize(
        ("changes", "match"),
        [
            (None, "changes must be an object"),
            ('{"remove_agents": ["summary"]}', "changes must be an object"),
            (["remove_agents"], "changes must be an object"),
            ({"remove_agents": "summary"}, "remove_agents must be a list of names"),
            ({"remove_agents": [1]}, "remove_agents must be a list of names"),
            ({"add_agents": {"name": "x"}}, "add_agents must be a list of objects"),
            ({"add_agents": ["x"]}, "add_agents must be a list of objects"),
            ({"add_agents": None}, "add_agents must be a list of objects"),
        ],
    )
    @pytest.mark.parametrize("dry_run", [True, False])
    async def test_refused_and_nothing_written(
        self, tmp_path: Path, changes: Any, match: str, dry_run: bool
    ) -> None:
        path = _write_ensemble(tmp_path, _COMPOSED_ENSEMBLE)
        handler = _project_handler(tmp_path)

        with pytest.raises(ValueError, match=match):
            await handler.update_ensemble(
                _update_args(changes=changes, dry_run=dry_run, backup=True)
            )

        assert path.read_text() == _COMPOSED_ENSEMBLE
        assert [p.name for p in path.parent.iterdir()] == ["composed.yaml"]

    async def test_multi_document_file_is_refused(self, tmp_path: Path) -> None:
        text = _COMPOSED_ENSEMBLE + "---\nname: second\n"
        path = _write_ensemble(tmp_path, text)
        handler = _project_handler(tmp_path)

        with pytest.raises(ValueError, match="not a single YAML document"):
            await handler.update_ensemble(
                _update_args(changes={"remove_agents": ["summary"]})
            )

        assert path.read_text() == text


class TestUpdateEnsembleWriteSafety:
    """The write is all-or-nothing and leaves no stray files."""

    @pytest.mark.parametrize("failing_step", ["fsync", "replace"])
    async def test_a_failed_write_leaves_target_intact_and_no_stray_files(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        failing_step: str,
    ) -> None:
        path = _write_ensemble(tmp_path, _COMPOSED_ENSEMBLE)
        handler = _project_handler(tmp_path)

        def _boom(*args: Any, **kwargs: Any) -> None:
            raise OSError("disk went away")

        monkeypatch.setattr(f"os.{failing_step}", _boom)

        with pytest.raises(OSError, match="disk went away"):
            await handler.update_ensemble(
                _update_args(changes={"remove_agents": ["summary"]}, backup=True)
            )
        monkeypatch.undo()

        assert path.read_text() == _COMPOSED_ENSEMBLE
        assert [p.name for p in path.parent.iterdir()] == ["composed.yaml"]

    async def test_a_read_only_file_is_refused_before_any_backup(
        self, tmp_path: Path
    ) -> None:
        path = _write_ensemble(tmp_path, _COMPOSED_ENSEMBLE)
        path.chmod(0o444)
        handler = _project_handler(tmp_path)

        try:
            with pytest.raises(ValueError, match="not writable"):
                await handler.update_ensemble(
                    _update_args(changes={"remove_agents": ["summary"]}, backup=True)
                )
        finally:
            path.chmod(0o644)

        assert path.read_text() == _COMPOSED_ENSEMBLE
        assert [p.name for p in path.parent.iterdir()] == ["composed.yaml"]

    async def test_the_new_file_keeps_the_old_file_mode(self, tmp_path: Path) -> None:
        path = _write_ensemble(tmp_path, _COMPOSED_ENSEMBLE)
        path.chmod(0o640)
        handler = _project_handler(tmp_path)

        await handler.update_ensemble(
            _update_args(changes={"remove_agents": ["summary"]})
        )

        assert path.stat().st_mode & 0o777 == 0o640

    async def test_the_backup_keeps_the_old_file_mode(self, tmp_path: Path) -> None:
        path = _write_ensemble(tmp_path, _COMPOSED_ENSEMBLE)
        path.chmod(0o600)
        handler = _project_handler(tmp_path)

        await handler.update_ensemble(
            _update_args(changes={"remove_agents": ["summary"]}, backup=True)
        )

        backup = path.parent / "composed.yaml.bak"
        assert backup.stat().st_mode & 0o777 == 0o600


class TestUpdateEnsembleYmlFile:
    async def test_a_yml_only_ensemble_is_found_and_updated(
        self, tmp_path: Path
    ) -> None:
        ensembles_dir = tmp_path / "ensembles"
        ensembles_dir.mkdir()
        path = ensembles_dir / "composed.yml"
        path.write_text(_COMPOSED_ENSEMBLE)
        handler = _project_handler(tmp_path)

        result = await handler.update_ensemble(
            _update_args(changes={"remove_agents": ["summary"]}, backup=True)
        )

        assert result["modified"] is True
        assert "summary" not in path.read_text()
        assert (ensembles_dir / "composed.yml.bak").read_text() == _COMPOSED_ENSEMBLE
        assert not (ensembles_dir / "composed.yaml").exists()


class TestUpdateEnsembleNestedName:
    async def test_a_name_with_a_separator_inside_the_scope_updates(
        self, tmp_path: Path
    ) -> None:
        path = _write_ensemble(tmp_path, _COMPOSED_ENSEMBLE)
        nested = path.parent / "sub" / "inner.yaml"
        nested.parent.mkdir()
        nested.write_text(_COMPOSED_ENSEMBLE)
        handler = _project_handler(tmp_path)

        result = await handler.update_ensemble(
            _update_args(
                ensemble_name="sub/inner",
                changes={"remove_agents": ["summary"]},
            )
        )

        assert result["modified"] is True
        assert "summary" not in nested.read_text()


_SHIPPED = Path(__file__).resolve().parents[4] / ".llm-orc/ensembles/agentic-serving"
_HEADER = "# Header comment\n#\n# more about this ensemble\n\n"


def _leading_comment_block(text: str) -> str:
    lines: list[str] = []
    for line in text.splitlines(keepends=True):
        if line.strip() and not line.startswith("#"):
            break
        lines.append(line)
    return "".join(lines)


class TestUpdateEnsembleTextFidelity:
    """What a rewrite keeps of the file's text."""

    async def test_leading_comment_block_is_written_back_verbatim(
        self, tmp_path: Path
    ) -> None:
        path = _write_ensemble(tmp_path, _HEADER + _COMPOSED_ENSEMBLE)
        handler = _project_handler(tmp_path)

        await handler.update_ensemble(
            _update_args(changes={"remove_agents": ["summary"]})
        )

        text = path.read_text()
        assert text.startswith(_HEADER + "name: composed\n")
        assert "summary" not in text

    async def test_non_ascii_is_written_as_itself(self, tmp_path: Path) -> None:
        path = _write_ensemble(tmp_path, _COMPOSED_ENSEMBLE)
        handler = _project_handler(tmp_path)

        await handler.update_ensemble(
            _update_args(
                changes={
                    "add_agents": [
                        {
                            "name": "greet",
                            "model_profile": "p",
                            "system_prompt": "héllo — café",
                        }
                    ]
                }
            )
        )

        text = path.read_text(encoding="utf-8")
        assert "héllo — café" in text
        assert "\\x" not in text
        assert "\\u" not in text

    async def test_multi_line_strings_are_written_in_block_style(
        self, tmp_path: Path
    ) -> None:
        path = _write_ensemble(tmp_path, _COMPOSED_ENSEMBLE)
        prompt = "first line\nsecond line\n"
        handler = _project_handler(tmp_path)

        await handler.update_ensemble(
            _update_args(
                changes={
                    "add_agents": [
                        {"name": "multi", "model_profile": "p", "system_prompt": prompt}
                    ]
                }
            )
        )

        text = path.read_text()
        assert "system_prompt: |" in text
        assert "  first line\n" in text
        assert yaml.safe_load(text)["agents"][-1]["system_prompt"] == prompt

    @pytest.mark.parametrize(
        "name",
        [
            "build-gated",
            "serving",
            "adequacy-judge",
            "write-tests",
            "recall-answer",
            "need-grep",
        ],
    )
    async def test_shipped_ensemble_round_trips_by_value(
        self, tmp_path: Path, name: str
    ) -> None:
        original = (_SHIPPED / f"{name}.yaml").read_text(encoding="utf-8")
        path = _write_ensemble(tmp_path, original, name=name)
        before = yaml.safe_load(original)
        handler = _project_handler(tmp_path)
        args = {"ensemble_name": name, "dry_run": False, "backup": False}

        await handler.update_ensemble(
            {
                **args,
                "changes": {"add_agents": [{"name": "zz-added", "model_profile": "p"}]},
            }
        )
        await handler.update_ensemble(
            {**args, "changes": {"remove_agents": ["zz-added"]}}
        )

        text = path.read_text(encoding="utf-8")
        assert yaml.safe_load(text) == before
        assert _leading_comment_block(text) == _leading_comment_block(original)
        assert EnsembleLoader().load_from_file(str(path)).name == before["name"]

    async def test_dry_run_note_says_what_is_kept_and_what_is_normalized(
        self, tmp_path: Path
    ) -> None:
        _write_ensemble(tmp_path, _COMPOSED_ENSEMBLE)
        handler = _project_handler(tmp_path)

        result = await handler.update_ensemble(
            _update_args(changes={"remove_agents": ["summary"]}, dry_run=True)
        )

        assert "only a leading block of unindented" in result["note"]
        assert "line endings are normalized" in result["note"]
        assert "backup" in result["note"]

    async def test_the_note_is_true_of_a_comment_after_a_marker_and_of_crlf(
        self, tmp_path: Path
    ) -> None:
        text = (
            "---\r\n# after the marker\r\nname: composed\r\ndescription: d\r\n"
            "agents:\r\n  # indented\r\n  - name: a\r\n    model_profile: p\r\n"
            "  - name: b\r\n    model_profile: p\r\n"
        )
        path = _write_ensemble(tmp_path, "")
        path.write_bytes(text.encode())
        handler = _project_handler(tmp_path)

        await handler.update_ensemble(_update_args(changes={"remove_agents": ["b"]}))

        written = path.read_bytes().decode()
        assert "after the marker" not in written
        assert "indented" not in written
        assert "\r" not in written


class TestRefusalsHideHostPaths:
    """A sibling file that does not parse must not leak its absolute path."""

    @staticmethod
    def _with_broken_sibling(tmp_path: Path) -> tuple[EnsembleCrudHandler, Path]:
        ensembles_dir = tmp_path / "ensembles"
        ensembles_dir.mkdir()
        (ensembles_dir / "ysyn.yaml").write_text("name: ysyn\nagents: [\n  - {\n")
        handler = _make_handler(
            ensemble_dirs=[str(ensembles_dir)], local_config_dir=tmp_path
        )
        return handler, ensembles_dir

    async def test_create_refusal_has_no_absolute_path(self, tmp_path: Path) -> None:
        handler, _ = self._with_broken_sibling(tmp_path)

        with pytest.raises(ValueError, match="invalid ensemble 'new'") as raised:
            await handler.create_ensemble(
                {"name": "new", "agents": [{"name": "c", "ensemble": "ysyn"}]}
            )

        assert str(tmp_path) not in str(raised.value)

    async def test_update_refusal_has_no_absolute_path(self, tmp_path: Path) -> None:
        handler, ensembles_dir = self._with_broken_sibling(tmp_path)
        (ensembles_dir / "mine.yaml").write_text(
            yaml.dump({"name": "mine", "description": "d", "agents": [_AGENT_X]})
        )

        with pytest.raises(ValueError, match="invalid ensemble 'mine'") as raised:
            await handler.update_ensemble(
                {
                    "ensemble_name": "mine",
                    "changes": {"add_agents": [{"name": "c", "ensemble": "ysyn"}]},
                }
            )

        assert str(tmp_path) not in str(raised.value)


class TestClientEffectTemplateCopy:
    """A template copy of a client-effect agent still loads."""

    def test_the_copied_agent_parses_back_to_the_same_agent(self) -> None:
        from llm_orc.schemas.agent_config import (
            ClientEffectAgentConfig,
            parse_agent_config,
        )

        agent = ClientEffectAgentConfig(
            name="run",
            client="run",
            command="${pick.command}",
            args="${pick.args}",
            depends_on=["pick"],
        )
        template = MagicMock()
        template.description = "d"
        template.agents = [agent]
        handler = _make_handler(find_ensemble_return=template)

        agents, _, _ = handler._copy_from_template("tmpl", "")

        copied = parse_agent_config(agents[0])
        assert isinstance(copied, ClientEffectAgentConfig)
        assert (copied.command, copied.args) == (agent.command, agent.args)
