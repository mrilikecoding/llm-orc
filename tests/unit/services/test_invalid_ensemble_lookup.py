"""An ensemble that exists but does not load is reported with its reason, by
every by-name path, never as 'not found'."""

# ruff: noqa: F811  (imported fixtures are redefined as test parameters)
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner

from llm_orc.cli import cli
from llm_orc.core.config.ensemble_config import EnsembleLoader
from llm_orc.services.orchestra_service import OrchestraService
from tests.unit.services.test_one_run_injection import (  # noqa: F401
    listing,
    project,
    service,
    state_dir,
)

BAD_WHEN = "${a.ok} or ${a.no}"
AGENTS: list[dict[str, Any]] = [
    {"name": "a", "script": "echo '{}'"},
    {"name": "n", "script": "echo n", "depends_on": ["a"], "when": BAD_WHEN},
]


def _write_broken(ensembles: Path, name: str, subdir: str = "") -> Path:
    path = ensembles / subdir / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.dump({"name": name, "description": "d", "agents": AGENTS}),
    )
    return path


class TestLoaderFindsTheUnloadable:
    def test_names_the_file_and_the_error(self, tmp_path: Path) -> None:
        _write_broken(tmp_path, "broken", subdir="grp")

        found = EnsembleLoader().find_unloadable(str(tmp_path), "broken")

        assert found is not None
        file_name, error = found
        assert file_name == "grp/broken.yaml"
        assert "invalid predicate" in str(error)

    def test_a_loadable_or_absent_name_is_none(self, tmp_path: Path) -> None:
        (tmp_path / "ok.yaml").write_text(
            yaml.dump({"name": "ok", "description": "d", "agents": AGENTS[:1]})
        )
        assert EnsembleLoader().find_unloadable(str(tmp_path), "ok") is None
        assert EnsembleLoader().find_unloadable(str(tmp_path), "ghost") is None


class TestServiceByNameLookups:
    async def test_invoke_says_why_the_ensemble_does_not_load(
        self, project: Path, service: OrchestraService
    ) -> None:
        _write_broken(project / ".llm-orc" / "ensembles", "broken")

        with pytest.raises(ValueError, match=r"broken.*does not load.*predicate") as e:
            await service.invoke({"ensemble_name": "broken", "input": "x"})

        assert "does not exist" not in str(e.value)
        assert str(e.value).count("'broken'") == 1
        assert str(project) not in str(e.value)

    async def test_invoke_streaming_says_why_it_does_not_load(
        self, project: Path, service: OrchestraService
    ) -> None:
        _write_broken(project / ".llm-orc" / "ensembles", "broken")

        with pytest.raises(ValueError, match=r"broken.*does not load.*predicate"):
            [
                e
                async for e in service.invoke_streaming(
                    {"ensemble_name": "broken", "input": "x"}
                )
            ]

    async def test_validate_says_why_it_does_not_load(
        self, project: Path, service: OrchestraService
    ) -> None:
        _write_broken(project / ".llm-orc" / "ensembles", "broken")

        with pytest.raises(ValueError, match=r"broken.*does not load.*predicate") as e:
            await service.validate_ensemble({"ensemble_name": "broken"})

        assert "not found" not in str(e.value)
        assert str(project) not in str(e.value)

    async def test_check_runnable_says_why_it_does_not_load(
        self, project: Path, service: OrchestraService
    ) -> None:
        _write_broken(project / ".llm-orc" / "ensembles", "broken")

        with pytest.raises(ValueError, match=r"broken.*does not load.*predicate") as e:
            await service.check_ensemble_runnable({"ensemble_name": "broken"})

        assert "not found" not in str(e.value)

    async def test_a_sibling_yaml_error_does_not_leak_the_host_path(
        self, project: Path, service: OrchestraService
    ) -> None:
        ensembles = project / ".llm-orc" / "ensembles"
        (ensembles / "ysyn.yaml").write_text("name: ysyn\nagents: [\n  - {\n")
        (ensembles / "parent.yaml").write_text(
            yaml.dump(
                {
                    "name": "parent",
                    "description": "d",
                    "agents": [{"name": "c", "ensemble": "ysyn"}],
                }
            )
        )

        with pytest.raises(ValueError, match=r"parent.*does not load") as e:
            await service.validate_ensemble({"ensemble_name": "parent"})

        assert "ysyn" in str(e.value)
        assert str(project) not in str(e.value)
        assert "<path>" in str(e.value)

    async def test_a_name_that_is_nowhere_is_still_not_found(
        self, project: Path, service: OrchestraService
    ) -> None:
        with pytest.raises(ValueError, match="Ensemble not found: ghost"):
            await service.validate_ensemble({"ensemble_name": "ghost"})


class TestCliInvokeByName:
    def test_config_dir_run_says_why_the_ensemble_does_not_load(
        self, tmp_path: Path
    ) -> None:
        _write_broken(tmp_path, "broken")

        result = CliRunner().invoke(
            cli, ["invoke", "broken", "hi", "--config-dir", str(tmp_path)]
        )

        assert result.exit_code != 0
        assert "does not load" in result.output
        assert "invalid predicate" in result.output
        assert "not found" not in result.output
