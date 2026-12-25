"""Which library llm-orc reads, seen through what first-start setup copies."""

import socket
from pathlib import Path

import pytest

import llm_orc
from llm_orc.core.config import library_source
from llm_orc.services.orchestra_service import OrchestraService


@pytest.fixture(autouse=True)
def beside(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Where a source checkout's own library would be: absent until a test
    makes it."""
    monkeypatch.delenv("LLM_ORC_LIBRARY_PATH", raising=False)
    monkeypatch.delenv("LLM_ORC_LIBRARY_SOURCE", raising=False)
    monkeypatch.setattr(
        library_source, "_PACKAGE_DIR", tmp_path / "install" / "src" / "llm_orc"
    )
    return tmp_path / "install" / "llm-orchestra-library"


@pytest.fixture
def cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "work"
    folder.mkdir()
    monkeypatch.chdir(folder)
    return folder


@pytest.fixture
def network_calls(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    calls: list[object] = []

    def refuse(*args: object, **_kwargs: object) -> None:
        calls.append(args)
        raise OSError("the network is off in this test")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    return calls


def _library(root: Path, marker: str) -> Path:
    """A library whose profile templates and config say which one it is."""
    for relative, text in {
        "ensembles/a-category/one.yaml": "name: one\nagents: []\n",
        f"profiles/{marker}.yaml": f"name: {marker}\nmodel: m\nprovider: p\n",
        "templates/global-config.yaml": f"model_profiles:\n  {marker}: {{}}\n",
    }.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text)
    return root


def _set_up() -> Path:
    """Build a service as a first start does; return the global config dir."""
    return OrchestraService().config_manager.global_config_dir


def _copied(global_dir: Path) -> list[str]:
    return sorted(path.stem for path in (global_dir / "profiles").glob("*.yaml"))


class TestLibrarySourceResolution:
    def test_a_populated_library_directory_is_the_source(self, cwd: Path) -> None:
        _library(cwd / "llm-orchestra-library", "checkout")

        global_dir = _set_up()

        assert _copied(global_dir) == ["checkout"]
        assert "checkout" in (global_dir / "config.yaml").read_text()

    def test_an_empty_library_directory_is_not_a_source(
        self, cwd: Path, beside: Path
    ) -> None:
        (cwd / "llm-orchestra-library").mkdir()
        _library(beside, "beside")

        assert _copied(_set_up()) == ["beside"]

    def test_an_empty_ensembles_directory_is_not_a_library(self, cwd: Path) -> None:
        library = cwd / "llm-orchestra-library"
        _library(library, "checkout")
        (library / "ensembles" / "a-category" / "one.yaml").unlink()
        (library / "ensembles" / "a-category").rmdir()

        assert _copied(_set_up()) == []

    def test_a_file_named_ensembles_is_not_a_library(self, cwd: Path) -> None:
        library = cwd / "llm-orchestra-library"
        (library / "profiles").mkdir(parents=True)
        (library / "profiles" / "checkout.yaml").write_text("name: checkout\n")
        (library / "ensembles").write_text("not a directory")

        assert _copied(_set_up()) == []

    def test_the_packaged_library_is_a_default_candidate_when_populated(
        self, cwd: Path, beside: Path
    ) -> None:
        _library(beside, "beside")

        assert _copied(_set_up()) == ["beside"]

    def test_the_packaged_library_wins_over_an_empty_cwd_checkout_with_source_local(
        self, cwd: Path, beside: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LLM_ORC_LIBRARY_SOURCE", "local")
        (cwd / "llm-orchestra-library").mkdir()
        _library(beside, "beside")

        assert _copied(_set_up()) == ["beside"]

    def test_an_empty_ensembles_dir_never_shadows_a_populated_packaged_library(
        self, cwd: Path, beside: Path
    ) -> None:
        (cwd / "llm-orchestra-library" / "ensembles").mkdir(parents=True)
        _library(beside, "beside")

        assert _copied(_set_up()) == ["beside"]

    def test_an_unrelated_cwd_ensembles_dir_is_never_served_as_the_library(
        self, cwd: Path
    ) -> None:
        (cwd / "llm-orchestra-library").mkdir()
        _library(cwd, "not-a-library")

        assert _copied(_set_up()) == []

    def test_a_profiles_only_env_path_is_trusted_on_its_own_existence(
        self, cwd: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        named = tmp_path / "profiles-only"
        (named / "profiles").mkdir(parents=True)
        (named / "profiles" / "named.yaml").write_text("name: named\n")
        monkeypatch.setenv("LLM_ORC_LIBRARY_PATH", str(named))
        _library(cwd / "llm-orchestra-library", "checkout")

        assert _copied(_set_up()) == ["named"]

    @pytest.mark.parametrize("named", ["missing", "a-file"])
    def test_an_env_path_that_is_not_a_directory_falls_through(
        self,
        cwd: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        named: str,
    ) -> None:
        (tmp_path / "a-file").write_text("")
        monkeypatch.setenv("LLM_ORC_LIBRARY_PATH", str(tmp_path / named))
        _library(cwd / "llm-orchestra-library", "checkout")

        assert _copied(_set_up()) == ["checkout"]


class TestRemoteSetting:
    @pytest.mark.parametrize("has_library", [True, False])
    def test_setup_asks_nothing_of_the_network(
        self,
        cwd: Path,
        monkeypatch: pytest.MonkeyPatch,
        network_calls: list[object],
        has_library: bool,
    ) -> None:
        monkeypatch.setenv("LLM_ORC_LIBRARY_SOURCE", "remote")
        if has_library:
            _library(cwd / "llm-orchestra-library", "checkout")

        global_dir = _set_up()

        assert network_calls == []
        assert _copied(global_dir) == (["checkout"] if has_library else [])
        assert "model_profiles" in (global_dir / "config.yaml").read_text()


class TestFirstStart:
    def test_an_existing_config_and_copied_template_are_left_alone(
        self, cwd: Path
    ) -> None:
        _library(cwd / "llm-orchestra-library", "checkout")
        global_dir = _set_up()
        (global_dir / "config.yaml").write_text("mine: true\n")
        (global_dir / "profiles" / "checkout.yaml").write_text("mine: true\n")
        (cwd / "llm-orchestra-library" / "profiles" / "later.yaml").write_text("a: 1\n")

        _set_up()

        assert (global_dir / "config.yaml").read_text() == "mine: true\n"
        assert (global_dir / "profiles" / "checkout.yaml").read_text() == "mine: true\n"
        assert _copied(global_dir) == ["checkout", "later"]

    def test_a_library_with_no_templates_leaves_the_packaged_config(
        self, cwd: Path
    ) -> None:
        (cwd / "llm-orchestra-library" / "ensembles" / "a-category").mkdir(parents=True)

        global_dir = _set_up()

        packaged = Path(llm_orc.__file__).parent / "templates" / "global-config.yaml"
        assert (global_dir / "config.yaml").read_text() == packaged.read_text()
        assert _copied(global_dir) == []

    def test_a_project_subfolder_does_not_see_the_roots_checkout(
        self, cwd: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (cwd / ".llm-orc").mkdir()
        (cwd / "sub").mkdir()
        _library(cwd / "llm-orchestra-library", "checkout")
        monkeypatch.chdir(cwd / "sub")

        assert _copied(_set_up()) == []
