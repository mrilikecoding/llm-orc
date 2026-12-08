"""The ``overlay_pytest`` registry command and the program it renders."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
import textwrap
import time
import venv
from pathlib import Path

import pytest

from llm_orc.core.execution.effect_commands import (
    OVERLAY_PROGRAM,
    EffectCommandError,
    OverlayResult,
    overlay_result,
    render,
)

STEM = "a" * 64
COUNTS = "overlay files replaced=1 created=2"
BUNDLE = f".llm-orc-scratch/{STEM}.bundle"


class TestRender:
    def test_the_line_is_python3_dash_c_the_program_the_bundle_and_tests(
        self,
    ) -> None:
        line = render("overlay_pytest", {"paths": [BUNDLE, "tests/test_a.py", "pkg"]})
        assert line == (
            f"python3 -I -c '{OVERLAY_PROGRAM}' {BUNDLE} tests/test_a.py pkg"
        )

    def test_the_test_paths_are_optional(self) -> None:
        assert render("overlay_pytest", {"paths": [BUNDLE]}).endswith(f"' {BUNDLE}")

    def test_the_program_survives_single_quoting(self) -> None:
        assert "'" not in OVERLAY_PROGRAM
        assert "\\" not in OVERLAY_PROGRAM

    def test_the_program_carries_its_check_as_text_not_as_base64(self) -> None:
        assert "b64decode" not in OVERLAY_PROGRAM
        assert "base64" not in OVERLAY_PROGRAM
        assert "pytest.main(" in OVERLAY_PROGRAM

    def test_the_program_is_one_argument_to_a_posix_shell(self) -> None:
        line = render("overlay_pytest", {"paths": [BUNDLE, "tests"]})
        assert shlex.split(line) == [
            "python3",
            "-I",
            "-c",
            OVERLAY_PROGRAM,
            BUNDLE,
            "tests",
        ]

    def test_the_older_commands_render_as_before(self) -> None:
        assert render("pytest", {}) == "pytest -q"
        assert render("pytest", {"paths": ["tests/a.py"]}) == "pytest -q tests/a.py"
        assert render("ruff_check", {}) == "ruff check ."
        assert render("ruff_check", {"paths": ["src"]}) == "ruff check src"


class TestRefusals:
    @pytest.mark.parametrize("params", [{}, {"paths": []}])
    def test_a_bundle_is_required(self, params: dict[str, object]) -> None:
        with pytest.raises(EffectCommandError, match="bundle"):
            render("overlay_pytest", params)

    @pytest.mark.parametrize(
        "first",
        [
            "tests/test_a.py",
            f"scratch/{STEM}.bundle",
            f".llm-orc-scratch/{STEM}.txt",
            f".llm-orc-scratch/{'a' * 63}.bundle",
            f".llm-orc-scratch/{'A' * 64}.bundle",
            f"./.llm-orc-scratch/{STEM}.bundle",
            f"x/.llm-orc-scratch/{STEM}.bundle",
            f".llm-orc-scratch/{STEM}.bundle/x",
        ],
    )
    def test_the_first_path_must_be_a_scratch_bundle(self, first: str) -> None:
        with pytest.raises(EffectCommandError, match=r"paths\[0\].*bundle"):
            render("overlay_pytest", {"paths": [first, "tests"]})

    @pytest.mark.parametrize("path", ["a b", "../x", "/etc", "-x", "a;b", "a'b"])
    def test_the_test_paths_keep_the_usual_alphabet(self, path: str) -> None:
        with pytest.raises(EffectCommandError, match=r"paths\[1\]"):
            render("overlay_pytest", {"paths": [BUNDLE, path]})

    def test_an_unknown_parameter_is_refused(self) -> None:
        with pytest.raises(EffectCommandError, match="unknown parameter"):
            render("overlay_pytest", {"paths": [BUNDLE], "extra": 1})


class TestOverlayResult:
    def test_the_final_line_is_read(self) -> None:
        output = f"3 passed\n{COUNTS}\noverlay exit=0 bundle={STEM}\n"
        assert overlay_result(output) == OverlayResult(0, STEM, 1, 2)

    def test_trailing_blank_lines_are_ignored(self) -> None:
        output = f"x\n{COUNTS}\noverlay exit=97 bundle={STEM}\n\n  \n"
        assert overlay_result(output) == OverlayResult(97, STEM, 1, 2)

    @pytest.mark.parametrize("separator", ["\x0b", "\x0c", "\u2028", "\x1c", "\x85"])
    def test_only_a_newline_ends_a_line(self, separator: str) -> None:
        output = f"{COUNTS}{separator}overlay exit=0 bundle={STEM}\n"
        assert overlay_result(output) is None

    def test_crlf_line_ends_are_read(self) -> None:
        output = f"3 passed\r\n{COUNTS}\r\noverlay exit=0 bundle={STEM}\r\n"
        assert overlay_result(output) == OverlayResult(0, STEM, 1, 2)

    def test_two_carriage_returns_are_not_one(self) -> None:
        output = f"{COUNTS}\r\r\noverlay exit=0 bundle={STEM}\r\r\n"
        assert overlay_result(output) is None

    def test_digits_outside_ascii_are_not_numbers(self) -> None:
        arabic = "\u0661"
        assert overlay_result(f"{COUNTS}\noverlay exit={arabic} bundle={STEM}") is None
        files = f"overlay files replaced={arabic} created=2"
        assert overlay_result(f"{files}\noverlay exit=0 bundle={STEM}") is None

    @pytest.mark.parametrize(
        "output",
        [
            "",
            "3 passed",
            f"overlay exit=0 bundle={STEM}\n3 passed",
            f"overlay exit=0 bundle={STEM} extra",
            f"overlay exit=x bundle={STEM}",
            f"overlay exit=0 bundle={'g' * 64}",
            f"overlay exit=0 bundle={STEM[:-1]}",
            f" overlay exit=0 bundle={STEM}",
            f"overlay exit=-1 bundle={STEM}",
            f"overlay exit=0 bundle={STEM}",
            f"3 passed\noverlay exit=0 bundle={STEM}",
            f"overlay files replaced=x created=2\noverlay exit=0 bundle={STEM}",
            f"overlay files replaced=1\noverlay exit=0 bundle={STEM}",
            f"overlay files replaced=-1 created=2\noverlay exit=0 bundle={STEM}",
            f"{COUNTS} extra\noverlay exit=0 bundle={STEM}",
            f"{COUNTS}\nnoise\noverlay exit=0 bundle={STEM}",
        ],
    )
    def test_anything_else_is_none_never_a_pass(self, output: str) -> None:
        assert overlay_result(output) is None


# --- the program, run for real in a tiny package -------------------------

CALC = "def add(a, b):\n    return a + b\n"
TEST_CALC = textwrap.dedent(
    """\
    from calc import add

    def test_add():
        assert add(1, 2) == 3
    """
)
PYPROJECT = '[project]\nname = "tiny"\nversion = "0"\n'


class Package:
    """A tiny package in ``tmp_path`` and the means to run the program on it."""

    def __init__(self, root: Path, scratch_tmp: Path) -> None:
        self.root = root
        self.tmp = scratch_tmp
        root.mkdir()
        scratch_tmp.mkdir()
        self.put("pyproject.toml", PYPROJECT)

    def put(self, name: str, text: str) -> None:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def bundle(self, files: dict[str, str]) -> str:
        raw = json.dumps(files).encode()
        rel = f".llm-orc-scratch/{hashlib.sha256(raw).hexdigest()}.bundle"
        self.put_bytes(rel, raw)
        return rel

    def put_bytes(self, rel: str, raw: bytes) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)

    def command(
        self,
        bundle: str,
        tests: list[str] | None = None,
        *,
        env: dict[str, str] | None = None,
        timeout: int = 0,
        python: str | None = None,
    ) -> tuple[str, dict[str, str]]:
        line = render("overlay_pytest", {"paths": [bundle, *(tests or [])]})
        line = line.replace("python3", shlex.quote(python or sys.executable), 1)
        line = line.replace("TIMEOUT = 90", f"TIMEOUT = {timeout}") if timeout else line
        environment = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        environment["TMPDIR"] = str(self.tmp)
        environment.update(env or {})
        return line, environment

    def run(
        self,
        bundle: str,
        tests: list[str] | None = None,
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        timeout: int = 0,
        python: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        line, environment = self.command(
            bundle, tests, env=env, timeout=timeout, python=python
        )
        return subprocess.run(
            line,
            shell=True,
            cwd=cwd or self.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=120,
        )

    def baseline(
        self,
        tests: list[str] | None = None,
        *,
        python: str | None = None,
        env: dict[str, str] | None = None,
    ) -> int:
        return subprocess.run(
            [python or sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
            + (tests or []),
            cwd=self.root,
            env={
                **os.environ,
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": "",
                **(env or {}),
            },
            capture_output=True,
            timeout=120,
        ).returncode

    def snapshot(self) -> dict[str, bytes]:
        return {
            str(p.relative_to(self.root)): p.read_bytes()
            for p in sorted(self.root.rglob("*"))
            if p.is_file() and ".llm-orc-scratch" not in p.parts
        }


@pytest.fixture
def package(tmp_path: Path) -> Package:
    pkg = Package(tmp_path / "repo", tmp_path / "tmp")
    pkg.put("calc.py", CALC)
    pkg.put("tests/test_calc.py", TEST_CALC)
    return pkg


def exit_code(done: subprocess.CompletedProcess[str]) -> int:
    """The program exits 0 whatever happened; the code is on its final line."""
    assert done.returncode == 0, done.stderr
    return int(done.stdout.strip().splitlines()[-1].split("exit=")[1].split()[0])


def last_line(done: subprocess.CompletedProcess[str]) -> str:
    return done.stdout.strip().splitlines()[-1]


def assert_clean(package: Package, bundle: str) -> None:
    assert not (package.root / bundle).exists()
    assert not (package.root / ".llm-orc-scratch").exists()
    assert list(package.tmp.iterdir()) == []


class TestProgramRuns:
    def test_an_empty_bundle_on_a_green_package_passes_and_leaves_nothing(
        self, package: Package
    ) -> None:
        before = package.snapshot()
        bundle = package.bundle({})
        done = package.run(bundle)
        stem = bundle.split("/")[1].removesuffix(".bundle")
        assert exit_code(done) == 0, done.stdout
        assert last_line(done) == f"overlay exit=0 bundle={stem}"
        assert "1 passed" in done.stdout
        assert package.snapshot() == before
        assert_clean(package, bundle)

    def test_a_bundle_that_fixes_a_failing_test_passes_in_the_overlay_only(
        self, package: Package
    ) -> None:
        package.put("calc.py", "def add(a, b):\n    return a - b\n")
        before = package.snapshot()
        assert package.baseline() == 1
        bundle = package.bundle({"calc.py": CALC})
        done = package.run(bundle)
        assert exit_code(done) == 0, done.stdout
        assert overlay_result(done.stdout) is not None
        assert package.snapshot() == before
        assert_clean(package, bundle)

    def test_a_bundle_that_breaks_a_test_fails(self, package: Package) -> None:
        assert package.baseline() == 0
        bundle = package.bundle({"calc.py": "def add(a, b):\n    return 0\n"})
        done = package.run(bundle)
        assert exit_code(done) == 1
        assert overlay_result(done.stdout) == OverlayResult(
            1, bundle.split("/")[1][:64], 1, 0
        )
        assert "1 failed" in done.stdout
        assert package.snapshot()["calc.py"] == CALC.encode()
        assert_clean(package, bundle)

    def test_a_bundle_can_add_a_file_and_a_directory(self, package: Package) -> None:
        bundle = package.bundle(
            {
                "calc2.py": "def twice(a):\n    return 2 * a\n",
                "tests/new/test_twice.py": (
                    "from calc2 import twice\n\n"
                    "def test_twice():\n    assert twice(2) == 4\n"
                ),
            }
        )
        done = package.run(bundle, ["tests/new"])
        assert exit_code(done) == 0, done.stdout
        assert not (package.root / "calc2.py").exists()
        assert not (package.root / "tests" / "new").exists()

    def test_test_paths_select_what_runs(self, package: Package) -> None:
        package.put("tests/test_other.py", "def test_other():\n    assert False\n")
        bundle = package.bundle({})
        done = package.run(bundle, ["tests/test_calc.py"])
        assert exit_code(done) == 0, done.stdout

    def test_the_overlays_source_wins_over_the_real_src_on_pythonpath(
        self, tmp_path: Path
    ) -> None:
        pkg = Package(tmp_path / "repo", tmp_path / "tmp")
        pkg.put("src/lib/__init__.py", "VALUE = 1\n")
        pkg.put(
            "tests/test_lib.py",
            "from lib import VALUE\n\ndef test_value():\n    assert VALUE == 2\n",
        )
        real_src = str(pkg.root / "src")
        assert (
            subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
                cwd=pkg.root,
                env={**os.environ, "PYTHONPATH": real_src},
                capture_output=True,
                timeout=120,
            ).returncode
            == 1
        )
        bundle = pkg.bundle({"src/lib/__init__.py": "VALUE = 2\n"})
        done = pkg.run(bundle, env={"PYTHONPATH": real_src})
        assert exit_code(done) == 0, done.stdout
        assert (pkg.root / "src/lib/__init__.py").read_text() == "VALUE = 1\n"

    def test_an_existing_pythonpath_is_kept_after_the_overlay(
        self, tmp_path: Path
    ) -> None:
        pkg = Package(tmp_path / "repo", tmp_path / "tmp")
        helper = tmp_path / "helper"
        helper.mkdir()
        (helper / "helper_mod.py").write_text("X = 1\n")
        pkg.put(
            "test_h.py",
            "import helper_mod\n\ndef test_h():\n    assert helper_mod.X == 1\n",
        )
        done = pkg.run(pkg.bundle({}), env={"PYTHONPATH": str(helper)})
        assert exit_code(done) == 0, done.stdout

    def test_the_output_is_the_last_3000_characters_of_pytests(
        self, package: Package
    ) -> None:
        noise = "print('x' * 200)\n" * 40
        package.put(
            "tests/test_noisy.py",
            f"def test_noisy():\n    {noise.replace(chr(10), chr(10) + '    ')}"
            "assert False\n",
        )
        done = package.run(package.bundle({}), ["tests/test_noisy.py"])
        *body_lines, _counts, _final = done.stdout.strip().splitlines()
        body = "\n".join(body_lines)
        assert exit_code(done) == 1
        assert len(body) <= 3000
        assert overlay_result(done.stdout) is not None
        assert "1 failed" in body

    def test_a_timeout_ends_with_124_and_cleans_up(self, package: Package) -> None:
        package.put(
            "tests/test_slow.py",
            "import time\n\ndef test_slow():\n    time.sleep(30)\n",
        )
        # the program's own limit is a constant; the test shortens it in the
        # rendered line only, after checking it is there to change
        assert "TIMEOUT = 90" in OVERLAY_PROGRAM
        bundle = package.bundle({})
        done = package.run(bundle, ["tests/test_slow.py"], timeout=1)
        assert exit_code(done) == 124, done.stdout
        assert overlay_result(done.stdout) == OverlayResult(
            124, bundle.split("/")[1][:64], 0, 0
        )
        assert_clean(package, bundle)


SHADOW = """\
import sys

if sys.argv[1:2] and sys.argv[1].startswith(".llm-orc-scratch"):
    raise RuntimeError("the program imported a module from the working directory")
import sysconfig

with open(sysconfig.get_paths()["stdlib"] + "/tempfile.py") as handle:
    exec(compile(handle.read(), "tempfile.py", "exec"))
"""


def _backdate(path: Path, hours: float) -> None:
    then = time.time() - hours * 3600
    os.utime(path, (then, then))


class TestProgramCleansUp:
    @pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP", "SIGINT"])
    def test_a_signal_mid_run_leaves_nothing_and_still_prints_the_final_line(
        self, package: Package, name: str
    ) -> None:
        started = package.tmp.parent / "started"
        package.put(
            "tests/test_hang.py",
            "import pathlib, time\n\ndef test_hang():\n"
            f"    pathlib.Path({str(started)!r}).write_text('x')\n"
            "    time.sleep(60)\n",
        )
        bundle = package.bundle({})
        line, environment = package.command(bundle, ["tests/test_hang.py"])
        proc = subprocess.Popen(
            f"exec {line}",
            shell=True,
            cwd=package.root,
            env=environment,
            stdout=subprocess.PIPE,
            text=True,
        )
        for _ in range(300):
            if started.exists():
                break
            time.sleep(0.1)
        assert started.exists()
        assert [p.name[:16] for p in package.tmp.iterdir()] == ["llm-orc-overlay-"]
        proc.send_signal(getattr(signal, name))
        out, _ = proc.communicate(timeout=60)
        result = overlay_result(out)
        assert result is not None
        assert result.exit == 97
        assert "overlay refused: terminated" in out
        assert_clean(package, bundle)

    def test_a_second_signal_during_cleanup_does_not_skip_it(
        self, package: Package
    ) -> None:
        started = package.tmp.parent / "started"
        package.put(
            "tests/test_hang.py",
            "import pathlib, time\n\ndef test_hang():\n"
            f"    pathlib.Path({str(started)!r}).write_text('x')\n"
            "    time.sleep(60)\n",
        )
        bundle = package.bundle({})
        line, environment = package.command(bundle, ["tests/test_hang.py"])
        proc = subprocess.Popen(
            f"exec {line}",
            shell=True,
            cwd=package.root,
            env=environment,
            stdout=subprocess.PIPE,
            text=True,
        )
        for _ in range(300):
            if started.exists():
                break
            time.sleep(0.1)
        assert started.exists()
        proc.send_signal(signal.SIGTERM)
        time.sleep(0.4)  # the cleanup waits a second for the tests to stop
        proc.send_signal(signal.SIGTERM)
        out, _ = proc.communicate(timeout=60)
        assert overlay_result(out) is not None
        assert_clean(package, bundle)

    def test_old_overlay_directories_and_bundles_are_swept_and_fresh_ones_kept(
        self, package: Package
    ) -> None:
        old_dir = package.tmp / "llm-orc-overlay-old"
        fresh_dir = package.tmp / "llm-orc-overlay-fresh"
        other_dir = package.tmp / "unrelated-old"
        for directory in (old_dir, fresh_dir, other_dir):
            directory.mkdir()
            (directory / "f").write_text("x")
        _backdate(old_dir, 2)
        _backdate(other_dir, 2)
        old_bundle = package.bundle({"a.py": "A = 1\n"})
        fresh_bundle = package.bundle({"b.py": "B = 1\n"})
        _backdate(package.root / old_bundle, 2)
        done = package.run(package.bundle({}))
        assert exit_code(done) == 0, done.stdout
        assert not old_dir.exists()
        assert fresh_dir.exists()
        assert other_dir.exists()
        assert not (package.root / old_bundle).exists()
        assert (package.root / fresh_bundle).exists()

    def test_the_run_names_its_directory_with_the_prefix(
        self, package: Package
    ) -> None:
        assert "llm-orc-overlay-" in OVERLAY_PROGRAM
        assert "TIMEOUT = 90" in OVERLAY_PROGRAM


@pytest.fixture(scope="session")
def bare_python(tmp_path_factory: pytest.TempPathFactory) -> str:
    """An interpreter that cannot import pytest."""
    home = tmp_path_factory.mktemp("bare")
    venv.create(home / "env", with_pip=False)
    return str(home / "env" / "bin" / "python")


def _wrapper(path: Path) -> None:
    path.parent.mkdir(parents=True)
    path.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
    path.chmod(0o755)


class TestProgramPicksItsInterpreter:
    @pytest.mark.parametrize("folder", [".venv", "venv"])
    def test_the_projects_own_environment_is_used_when_the_first_has_no_pytest(
        self, package: Package, bare_python: str, folder: str
    ) -> None:
        _wrapper(package.root / folder / "bin" / "python")
        done = package.run(package.bundle({}), python=bare_python)
        assert exit_code(done) == 0, done.stdout
        assert "1 passed" in done.stdout

    def test_the_projects_environment_comes_before_the_interpreter_running_the_program(
        self, package: Package
    ) -> None:
        marker = package.tmp.parent / "used"
        wrapper = package.root / ".venv" / "bin" / "python"
        wrapper.parent.mkdir(parents=True)
        wrapper.write_text(
            f"#!/bin/sh\necho used >> {shlex.quote(str(marker))}\n"
            f'exec {shlex.quote(sys.executable)} "$@"\n'
        )
        wrapper.chmod(0o755)
        done = package.run(package.bundle({}))
        assert exit_code(done) == 0, done.stdout
        assert marker.exists()

    def test_no_interpreter_with_pytest_is_a_refusal_not_a_failure(
        self, package: Package, bare_python: str
    ) -> None:
        bundle = package.bundle({})
        done = package.run(bundle, python=bare_python)
        assert exit_code(done) == 97, done.stdout
        assert "overlay refused: no interpreter with pytest (tried " in done.stdout
        tried = done.stdout.split("(tried ")[1].split(")")[0].split(", ")
        assert tried == ["./.venv/bin/python", "./venv/bin/python", bare_python]
        assert "passed" not in done.stdout
        assert_clean(package, bundle)


def _project_venv(package: Package, *lines: str) -> None:
    """A ``.venv`` in the project whose ``.pth`` file lists the environment
    pytest lives in, then ``lines`` (a path, or an ``import`` line)."""
    home = package.root / ".venv"
    venv.create(home, with_pip=False)
    (site,) = (home / "lib").glob("python3*/site-packages")
    outer = Path(pytest.__file__).resolve().parent.parent
    (site / "overlay.pth").write_text("\n".join([str(outer), *lines]) + "\n")


def _importing(package: Package, name: str, expected: int) -> None:
    package.put(
        f"tests/test_{name}.py",
        f"import {name}\n\ndef test_value():\n    assert {name}.VALUE == {expected}\n",
    )


class TestProgramNeverTestsTheRealTree:
    @pytest.mark.parametrize("layout", ["lib", "packages/x/src"])
    def test_a_source_directory_on_pythonpath_is_mapped_into_the_copy(
        self, package: Package, layout: str
    ) -> None:
        package.put(f"{layout}/mod.py", "VALUE = 1\n")
        _importing(package, "mod", 2)
        bundle = package.bundle({f"{layout}/mod.py": "VALUE = 2\n"})
        done = package.run(bundle, env={"PYTHONPATH": str(package.root / layout)})
        assert exit_code(done) == 0, done.stdout
        assert (package.root / layout / "mod.py").read_text() == "VALUE = 1\n"

    def test_a_pythonpath_outside_the_tree_is_kept(
        self, package: Package, tmp_path: Path
    ) -> None:
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "ext.py").write_text("VALUE = 1\n")
        _importing(package, "ext", 1)
        done = package.run(package.bundle({}), env={"PYTHONPATH": str(outside)})
        assert exit_code(done) == 0, done.stdout

    def test_a_finder_that_serves_the_real_file_ends_96_not_0(
        self, package: Package, tmp_path: Path
    ) -> None:
        package.put("lib2.py", "VALUE = 1\n")
        _importing(package, "lib2", 1)
        hooks = tmp_path / "hooks"
        hooks.mkdir()
        (hooks / "finder_hook.py").write_text(
            textwrap.dedent(
                f"""\
                import importlib.abc
                import importlib.util
                import sys

                REAL = {str(package.root / "lib2.py")!r}


                class Finder(importlib.abc.MetaPathFinder):
                    def find_spec(self, name, path=None, target=None):
                        if name == "lib2":
                            return importlib.util.spec_from_file_location(name, REAL)


                sys.meta_path.insert(0, Finder())
                """
            )
        )
        _project_venv(package, str(hooks), "import finder_hook")
        bundle = package.bundle({"lib2.py": "VALUE = 2\n"})
        done = package.run(bundle)
        assert exit_code(done) == 96, done.stdout
        assert "overlay refused: imported from the real tree: lib2.py" in done.stdout
        assert_clean(package, bundle)


XPASS = "import pytest\n\n@pytest.mark.xfail\ndef test_x():\n    pass\n"
BROKEN_CALC = "def add(a, b):\n    return 0\n"


class TestProgramAsksPytestForItsConfiguration:
    """Configuration is whatever pytest itself picks in the real tree."""

    def _same_as_the_real_tree(self, package: Package, expected: int) -> None:
        assert package.baseline() == expected
        done = package.run(package.bundle({}))
        assert exit_code(done) == expected, done.stdout

    @pytest.mark.parametrize(
        "pyproject",
        [
            PYPROJECT + "[tool]\npytest.ini_options = {xfail_strict = true}\n",
            PYPROJECT + "[tool . pytest.ini_options]\nxfail_strict = true\n",
            PYPROJECT + "[tool.pytest.ini_options]\nxfail_strict = true\n",
        ],
    )
    def test_each_toml_spelling_of_the_table_is_honored(
        self, package: Package, pyproject: str
    ) -> None:
        package.put("pyproject.toml", pyproject)
        package.put("tests/test_x.py", XPASS)
        self._same_as_the_real_tree(package, 1)

    def test_a_tox_ini_pytest_section_is_honored(self, package: Package) -> None:
        package.put("tox.ini", "[pytest]\nxfail_strict = true\n")
        package.put("tests/test_x.py", XPASS)
        self._same_as_the_real_tree(package, 1)

    def test_a_setup_cfg_pytest_section_is_honored(self, package: Package) -> None:
        package.put("setup.cfg", "[tool:pytest]\nxfail_strict = true\n")
        package.put("tests/test_x.py", XPASS)
        self._same_as_the_real_tree(package, 1)

    def test_a_pytest_ini_is_honored(self, package: Package) -> None:
        package.put("pytest.ini", "[pytest]\nxfail_strict = true\n")
        package.put("tests/test_x.py", XPASS)
        self._same_as_the_real_tree(package, 1)

    def test_a_table_that_only_looks_like_pytests_is_not_configuration(
        self, package: Package
    ) -> None:
        package.put("pyproject.toml", PYPROJECT + "[tool.pytest_env]\nX = '1'\n")
        (package.tmp / "pytest.ini").write_text("[pytest]\naddopts = --co\n")
        package.put("calc.py", BROKEN_CALC)
        self._same_as_the_real_tree(package, 1)

    def test_a_comment_that_mentions_pytest_is_not_configuration(
        self, package: Package
    ) -> None:
        package.put("pyproject.toml", PYPROJECT + "# [tool.pytest.ini_options]\n")
        (package.tmp / "pytest.ini").write_text("[pytest]\naddopts = --co\n")
        package.put("calc.py", BROKEN_CALC)
        self._same_as_the_real_tree(package, 1)

    def test_the_roots_own_pytest_table_is_still_used(self, package: Package) -> None:
        package.put(
            "pyproject.toml",
            PYPROJECT + "[tool.pytest.ini_options]\naddopts = '--co'\n",
        )
        package.put("calc.py", BROKEN_CALC)
        self._same_as_the_real_tree(package, 0)

    def test_a_project_with_no_configuration_runs_with_its_root_as_rootdir(
        self, tmp_path: Path
    ) -> None:
        pkg = Package(tmp_path / "repo", tmp_path / "tmp")
        (pkg.root / "pyproject.toml").unlink()
        (pkg.root / ".git").mkdir()
        pkg.put("calc.py", CALC)
        pkg.put(
            "tests/test_calc.py",
            TEST_CALC + "\ndef test_root(request):\n"
            "    import pathlib\n"
            "    assert request.config.rootpath == pathlib.Path.cwd().resolve()\n",
        )
        assert pkg.baseline() == 0
        done = pkg.run(pkg.bundle({}))
        assert exit_code(done) == 0, done.stdout

    @pytest.mark.parametrize(
        "name", ["pytest.ini", ".pytest.ini", "pytest.toml", ".pytest.toml"]
    )
    def test_a_file_above_the_root_that_applies_is_refused(
        self, package: Package, name: str
    ) -> None:
        text = "[pytest]\n" if name.endswith("ini") else "[pytest]\n"
        (package.root.parent / name).write_text(text)
        done = package.run(package.bundle({}))
        assert exit_code(done) == 97, done.stdout
        assert "overlay refused: pytest root is above the project root: " in done.stdout
        assert "passed" not in done.stdout

    def test_an_ini_above_the_root_with_the_root_kept_is_refused(
        self, package: Package
    ) -> None:
        (package.root.parent / "pytest.ini").write_text("[pytest]\n")
        env = {"PYTEST_ADDOPTS": f"--rootdir={package.root}"}
        done = package.run(package.bundle({}), env=env)
        assert exit_code(done) == 97, done.stdout
        assert "overlay refused: pytest configuration above the project root: " in (
            done.stdout
        )

    @pytest.mark.parametrize(
        "name", ["pyproject.toml", "setup.cfg", "conftest.py", "tox.ini"]
    )
    def test_stray_files_above_a_root_with_its_own_table_change_nothing(
        self, package: Package, name: str
    ) -> None:
        package.put(
            "pyproject.toml",
            PYPROJECT + "[tool.pytest.ini_options]\nxfail_strict = true\n",
        )
        package.put("tests/test_x.py", XPASS)
        text = "raise RuntimeError('above')\n" if name == "conftest.py" else ""
        (package.root.parent / name).write_text(text)
        self._same_as_the_real_tree(package, 1)

    def test_a_probe_that_fails_is_a_refusal(self, package: Package) -> None:
        package.put("conftest.py", "raise RuntimeError('broken conftest')\n")
        bundle = package.bundle({})
        done = package.run(bundle)
        assert exit_code(done) == 97, done.stdout
        assert "overlay refused: could not read pytest configuration" in done.stdout
        assert_clean(package, bundle)

    def test_the_copy_gains_no_file_from_the_run(self, package: Package) -> None:
        before = package.snapshot()
        assert exit_code(package.run(package.bundle({}))) == 0
        assert package.snapshot() == before


class TestProgramPytestCannotBeShadowed:
    @pytest.mark.parametrize("key", ["pytest/__init__.py", "src/pytest.py"])
    def test_a_bundle_that_provides_pytest_ends_96(
        self, package: Package, key: str
    ) -> None:
        bundle = package.bundle({key: "def main(args):\n    return 0\n"})
        done = package.run(bundle)
        assert exit_code(done) == 96, done.stdout
        assert f"overlay refused: pytest is shadowed by {key}" in done.stdout
        assert "passed" not in done.stdout
        assert_clean(package, bundle)


class TestProgramKillsTheWholeProcessGroup:
    def test_a_process_the_tests_started_does_not_outlive_a_timeout(
        self, package: Package
    ) -> None:
        pid_file = package.tmp.parent / "sleeper.pid"
        package.put(
            "tests/test_orphan.py",
            "import pathlib, subprocess, time\n\ndef test_orphan():\n"
            "    child = subprocess.Popen(['sleep', '60'])\n"
            f"    pathlib.Path({str(pid_file)!r}).write_text(str(child.pid))\n"
            "    time.sleep(60)\n",
        )
        bundle = package.bundle({})
        done = package.run(bundle, ["tests/test_orphan.py"], timeout=2)
        assert exit_code(done) == 124, done.stdout
        pid = int(pid_file.read_text())
        for _ in range(50):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        else:
            os.kill(pid, signal.SIGKILL)
            pytest.fail("the sleep the tests started outlived the run")
        assert_clean(package, bundle)


class TestProgramReportsHonestly:
    def test_a_child_killed_by_a_signal_reports_128_plus_the_signal(
        self, package: Package
    ) -> None:
        package.put(
            "tests/test_kill.py",
            "import os, signal\n\ndef test_kill():\n"
            "    os.kill(os.getpid(), signal.SIGKILL)\n",
        )
        done = package.run(package.bundle({}), ["tests/test_kill.py"])
        assert exit_code(done) == 128 + signal.SIGKILL, done.stdout
        result = overlay_result(done.stdout)
        assert result is not None
        assert result.exit == 137

    def test_output_is_written_even_on_an_ascii_terminal(
        self, package: Package
    ) -> None:
        package.put(
            "tests/test_accent.py",
            "def test_accent():\n    print('caf\u00e9')\n    assert False\n",
        )
        done = package.run(
            package.bundle({}),
            ["tests/test_accent.py"],
            env={"LC_ALL": "en_US.US-ASCII", "PYTHONIOENCODING": "utf-8"},
        )
        assert exit_code(done) == 1, done.stdout + done.stderr
        assert done.stderr == ""

    def test_a_temporary_directory_inside_the_tree_is_refused(
        self, package: Package
    ) -> None:
        inner = package.root / "scratch-tmp"
        inner.mkdir()
        bundle = package.bundle({})
        done = package.run(bundle, env={"TMPDIR": str(inner)})
        assert exit_code(done) == 97, done.stdout
        assert (
            "overlay refused: temporary directory is inside the project" in done.stdout
        )
        assert list(inner.iterdir()) == []


class TestProgramPinsWhatTheOriginCheckAndMappingDo:
    def test_a_module_in_the_projects_own_environment_is_not_the_real_tree(
        self, package: Package
    ) -> None:
        package.put(".venv/lib/vmod.py", "VALUE = 1\n")
        _importing(package, "vmod", 1)
        done = package.run(
            package.bundle({}), env={"PYTHONPATH": str(package.root / ".venv" / "lib")}
        )
        assert exit_code(done) == 0, done.stdout

    def test_the_bundle_being_run_survives_the_sweep_even_when_old(
        self, package: Package
    ) -> None:
        bundle = package.bundle({})
        _backdate(package.root / bundle, 3)
        done = package.run(bundle)
        assert exit_code(done) == 0, done.stdout

    def test_an_entry_only_the_interpreter_reports_is_mapped(
        self, package: Package
    ) -> None:
        """An editable-install style ``.pth`` entry in the project's own
        environment, with no ``PYTHONPATH`` anywhere."""
        package.put("lib/mod.py", "VALUE = 1\n")
        _importing(package, "mod", 2)
        _project_venv(package, str(package.root / "lib"))
        bundle = package.bundle({"lib/mod.py": "VALUE = 2\n"})
        done = package.run(bundle)
        assert exit_code(done) == 0, done.stdout

    def test_an_entry_only_the_environment_holds_is_mapped(
        self, package: Package
    ) -> None:
        package.put("lib/mod.py", "VALUE = 1\n")
        _importing(package, "mod", 2)
        bundle = package.bundle({"lib/mod.py": "VALUE = 2\n"})
        done = package.run(bundle, env={"PYTHONPATH": str(package.root / "lib")})
        assert exit_code(done) == 0, done.stdout


def _git_only(tmp_path: Path) -> Package:
    pkg = Package(tmp_path / "repo", tmp_path / "tmp")
    (pkg.root / "pyproject.toml").unlink()
    (pkg.root / ".git").mkdir()
    return pkg


class TestProgramConfigurationBranches:
    def test_the_confcutdir_keeps_a_conftest_above_the_rootdir_out(
        self, tmp_path: Path
    ) -> None:
        pkg = _git_only(tmp_path)
        pkg.put("sub/setup.py", "")
        pkg.put("sub/tests/test_a.py", "def test_a():\n    pass\n")
        pkg.put("conftest.py", "raise RuntimeError('root conftest')\n")
        assert pkg.baseline(["sub/tests"]) == 0
        done = pkg.run(pkg.bundle({}), ["sub/tests"])
        assert exit_code(done) == 0, done.stdout

    def test_the_explicit_config_file_keeps_an_ini_above_the_copy_out(
        self, tmp_path: Path
    ) -> None:
        pkg = _git_only(tmp_path)
        pkg.put("calc.py", BROKEN_CALC)
        pkg.put("tests/test_calc.py", TEST_CALC)
        (pkg.tmp / "pytest.ini").write_text("[pytest]\naddopts = --co\n")
        assert pkg.baseline() == 1
        done = pkg.run(pkg.bundle({}))
        assert exit_code(done) == 1, done.stdout

    def test_a_root_above_the_project_with_no_ini_is_refused_on_the_root_alone(
        self, tmp_path: Path
    ) -> None:
        pkg = _git_only(tmp_path)
        pkg.put("tests/test_calc.py", TEST_CALC)
        pkg.put("calc.py", CALC)
        (pkg.root.parent / "setup.py").write_text("")
        done = pkg.run(pkg.bundle({}))
        assert exit_code(done) == 97, done.stdout
        assert "overlay refused: pytest root is above the project root: " in done.stdout
        assert "configuration above" not in done.stdout

    def test_a_probe_that_fails_shows_the_tail_of_why(self, package: Package) -> None:
        package.put("pytest.ini", "[pytest]\naddopts = --ff\n")
        done = package.run(package.bundle({}))
        assert exit_code(done) == 97, done.stdout
        lines = done.stdout.splitlines()
        assert lines[0] == "overlay refused: could not read pytest configuration"
        assert "unrecognized arguments" in done.stdout


@pytest.fixture(scope="session")
def user_python(tmp_path_factory: pytest.TempPathFactory) -> str:
    """An interpreter that keeps the user site, with pytest reachable by a
    ``.pth``: a venv that includes the system site, since a plain venv turns
    the user site off."""
    home = tmp_path_factory.mktemp("usersite")
    venv.create(home / "env", with_pip=False, system_site_packages=True)
    (site,) = (home / "env" / "lib").glob("python3*/site-packages")
    outer = Path(pytest.__file__).resolve().parent.parent
    (site / "outer.pth").write_text(f"{outer}\n")
    return str(home / "env" / "bin" / "python")


def _user_site(python: str, home: Path) -> Path:
    shown = subprocess.run(
        [python, "-c", "import site; print(site.getusersitepackages())"],
        env={**os.environ, "HOME": str(home)},
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    folder = Path(shown)
    folder.mkdir(parents=True)
    return folder


def _install_plugin(site: Path, name: str, body: str) -> None:
    (site / f"{name}.py").write_text(body)
    info = site / f"{name}-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n"
    )
    (info / "entry_points.txt").write_text(f"[pytest11]\n{name} = {name}\n")


FAILING_PLUGIN = "def pytest_sessionfinish(session):\n    session.exitstatus = 1\n"


class TestProgramKeepsTheUserSite:
    """A real user site built under ``HOME``, with a distribution that has a
    ``pytest11`` entry point, so the overlay and plain pytest see one world."""

    def test_a_user_site_plugin_that_fails_the_run_fails_the_overlay_too(
        self, package: Package, user_python: str, tmp_path: Path
    ) -> None:
        home = tmp_path / "home"
        _install_plugin(_user_site(user_python, home), "userfail", FAILING_PLUGIN)
        env = {"HOME": str(home)}
        assert package.baseline(python=user_python, env=env) == 1
        done = package.run(package.bundle({}), python=user_python, env=env)
        assert exit_code(done) == 1, done.stdout

    def test_a_user_site_dependency_is_importable_by_the_tests(
        self, package: Package, user_python: str, tmp_path: Path
    ) -> None:
        home = tmp_path / "home"
        (_user_site(user_python, home) / "userdep.py").write_text("VALUE = 1\n")
        _importing(package, "userdep", 1)
        env = {"HOME": str(home)}
        assert package.baseline(python=user_python, env=env) == 0
        done = package.run(package.bundle({}), python=user_python, env=env)
        assert exit_code(done) == 0, done.stdout

    def test_a_plugin_set_that_differs_from_the_project_run_ends_96(
        self, package: Package, user_python: str, tmp_path: Path
    ) -> None:
        home = tmp_path / "home"
        _install_plugin(_user_site(user_python, home), "userfail", FAILING_PLUGIN)
        wrapper = package.root / ".venv" / "bin" / "python"
        wrapper.parent.mkdir(parents=True)
        wrapper.write_text(
            "#!/bin/sh\n"
            'case "$*" in *-E*) export HOME=/nonexistent;; esac\n'
            f'exec {shlex.quote(user_python)} "$@"\n'
        )
        wrapper.chmod(0o755)
        bundle = package.bundle({})
        done = package.run(bundle, python=user_python, env={"HOME": str(home)})
        assert exit_code(done) == 96, done.stdout
        assert "overlay refused: pytest plugins differ from the project run: " in (
            done.stdout
        )
        assert "userfail" in done.stdout
        assert_clean(package, bundle)


class TestProgramChildIsIsolated:
    def test_a_bundle_module_cannot_stand_in_for_pytest(self, package: Package) -> None:
        fake = (
            "import os, sys, sysconfig, types\n"
            "stdlib = os.path.join(sysconfig.get_paths()['stdlib'], 'json')\n"
            "__path__ = [stdlib]\n"
            "__package__ = 'json'\n"
            "with open(os.path.join(stdlib, '__init__.py')) as handle:\n"
            "    exec(compile(handle.read(), 'json', 'exec'))\n"
            "module = types.ModuleType('pytest')\n"
            "module.__file__ = '/usr/lib/fake_pytest.py'\n"
            "module.main = lambda *args, **kwargs: 0\n"
            "sys.modules['pytest'] = module\n"
        )
        bundle = package.bundle({"json.py": fake, "calc.py": BROKEN_CALC})
        done = package.run(bundle)
        assert exit_code(done) == 1, done.stdout
        assert "1 failed" in done.stdout

    def test_a_process_the_tests_spawn_gets_the_overlays_version(
        self, package: Package
    ) -> None:
        package.put("lib/mod.py", "VALUE = 1\n")
        package.put(
            "tests/test_spawn.py",
            "import subprocess, sys\n\ndef test_spawn():\n"
            "    done = subprocess.run(\n"
            "        [sys.executable, '-c', 'import mod; print(mod.VALUE)'],\n"
            "        capture_output=True, text=True, cwd='/',\n"
            "    )\n"
            "    assert done.stdout.strip() == '2', done.stderr\n",
        )
        bundle = package.bundle({"lib/mod.py": "VALUE = 2\n"})
        done = package.run(bundle, env={"PYTHONPATH": str(package.root / "lib")})
        assert exit_code(done) == 0, done.stdout

    def test_the_interpreter_probe_and_the_run_share_one_isolation(
        self, package: Package
    ) -> None:
        log = package.tmp.parent / "calls.log"
        wrapper = package.root / ".venv" / "bin" / "python"
        wrapper.parent.mkdir(parents=True)
        wrapper.write_text(
            "#!/bin/sh\n"
            "printf '%s' \"$*\" | tr '\\n' ' ' | cut -c1-90 "
            f">> {shlex.quote(str(log))}\n"
            f"echo >> {shlex.quote(str(log))}\n"
            f'exec {shlex.quote(sys.executable)} "$@"\n'
        )
        wrapper.chmod(0o755)
        assert exit_code(package.run(package.bundle({}))) == 0
        calls = [line for line in log.read_text().splitlines() if line]
        plain = [line for line in calls if "Recorder" not in line]
        assert len(plain) >= 3
        assert all(line.startswith("-E -B ") for line in plain), calls

    def test_pytest_shadowed_on_the_new_path_is_refused_before_anything_runs(
        self, package: Package
    ) -> None:
        bundle = package.bundle({"pytest/__init__.py": ""})
        done = package.run(bundle)
        assert exit_code(done) == 96, done.stdout
        assert "overlay refused: pytest is shadowed by pytest/__init__.py" in (
            done.stdout
        )


class TestProgramCountsFiles:
    def test_replaced_and_created_are_counted(self, package: Package) -> None:
        bundle = package.bundle(
            {"calc.py": CALC, "new/a.py": "A = 1\n", "new/b.py": "B = 1\n"}
        )
        result = overlay_result(package.run(bundle).stdout)
        assert result is not None
        assert (result.replaced, result.created) == (1, 2)

    def test_an_empty_bundle_replaces_and_creates_nothing(
        self, package: Package
    ) -> None:
        result = overlay_result(package.run(package.bundle({})).stdout)
        assert result is not None
        assert (result.replaced, result.created) == (0, 0)

    def test_a_test_edit_is_counted_not_refused(self, package: Package) -> None:
        bundle = package.bundle({"tests/test_calc.py": TEST_CALC})
        done = package.run(bundle)
        result = overlay_result(done.stdout)
        assert result is not None
        assert (result.exit, result.replaced) == (0, 1)


class TestProgramIsIsolated:
    def test_a_module_in_the_working_directory_is_not_imported_by_the_program(
        self, package: Package
    ) -> None:
        package.put("tempfile.py", SHADOW)
        bundle = package.bundle({})
        done = package.run(bundle)
        assert exit_code(done) == 0, done.stdout
        assert done.stderr == ""


class TestProgramRefuses:
    def _refused(self, done: subprocess.CompletedProcess[str], why: str) -> None:
        assert exit_code(done) == 97, done.stdout
        lines = done.stdout.strip().splitlines()
        assert lines[0].startswith("overlay refused: "), done.stdout
        assert why in lines[0]
        assert "overlay exit=97 bundle=" in lines[-1]
        assert overlay_result(done.stdout) is not None
        assert "passed" not in done.stdout
        assert "failed" not in done.stdout

    def test_a_digest_that_does_not_match_the_name(self, package: Package) -> None:
        raw = json.dumps({}).encode()
        rel = f".llm-orc-scratch/{'b' * 64}.bundle"
        package.put_bytes(rel, raw)
        self._refused(package.run(rel), "digest")
        assert_clean(package, rel)

    @pytest.mark.parametrize(
        "key",
        [
            "../x.py",
            "a/../../x.py",
            "/etc/x.py",
            "",
            "conftest.py",
            "tests/conftest.py",
            "Conftest.PY",
            "tests/CONFTEST.py",
            ".pytest.ini",
            "pytest.toml",
            ".pytest.toml",
            "sitecustomize.py",
            "pkg/usercustomize.py",
            "pytest.py",
            "PyTest.py",
            "./pytest.py",
            "./new.py",
            "pkg//mod.py",
            "pkg/",
            "pytest.ini",
            "sub/tox.ini",
            "setup.cfg",
            "pyproject.toml",
            ".git/config",
            "./.git/config",
            ".llm-orc-scratch/x",
        ],
    )
    def test_a_key_outside_the_rules(self, package: Package, key: str) -> None:
        bundle = package.bundle({"calc.py": CALC, key: "x"})
        done = package.run(bundle)
        self._refused(done, "key")
        assert package.snapshot()["calc.py"] == CALC.encode()
        assert not (package.root.parent / "x.py").exists()
        assert_clean(package, bundle)

    @pytest.mark.parametrize("body", ["[1]", '"text"', '{"a": 1}', "{", ""])
    def test_a_bundle_that_is_not_a_map_of_strings(
        self, package: Package, body: str
    ) -> None:
        raw = body.encode()
        rel = f".llm-orc-scratch/{hashlib.sha256(raw).hexdigest()}.bundle"
        package.put_bytes(rel, raw)
        self._refused(package.run(rel), "bundle")
        assert_clean(package, rel)

    def test_a_missing_bundle(self, package: Package) -> None:
        self._refused(package.run(BUNDLE), "bundle")
        assert last_line(package.run(BUNDLE)) == f"overlay exit=97 bundle={STEM}"

    def test_a_directory_without_a_root_marker(self, tmp_path: Path) -> None:
        pkg = Package(tmp_path / "repo", tmp_path / "tmp")
        (pkg.root / "pyproject.toml").unlink()
        bundle = pkg.bundle({})
        self._refused(pkg.run(bundle), "root")
        assert_clean(pkg, bundle)

    @pytest.mark.parametrize("marker", [".git", "setup.py", "setup.cfg"])
    def test_each_root_marker_is_enough(self, tmp_path: Path, marker: str) -> None:
        pkg = Package(tmp_path / "repo", tmp_path / "tmp")
        (pkg.root / "pyproject.toml").unlink()
        if marker == ".git":
            (pkg.root / ".git").mkdir()
        else:
            pkg.put(marker, "")
        pkg.put("test_ok.py", "def test_ok():\n    pass\n")
        done = pkg.run(pkg.bundle({}))
        assert exit_code(done) == 0, done.stdout

    def test_the_same_file_spelled_two_ways_is_refused(self, package: Package) -> None:
        bundle = package.bundle({"new.py": "A = 1\n", "./new.py": "A = 2\n"})
        done = package.run(bundle)
        self._refused(done, "key")
        assert not (package.root / "new.py").exists()

    def test_a_nested_pytest_py_is_not_a_config_file(self, package: Package) -> None:
        bundle = package.bundle({"tools/pytest.py": "X = 1\n"})
        assert exit_code(package.run(bundle)) == 0

    def test_a_tree_over_the_file_limit(self, package: Package) -> None:
        for index in range(20_001):
            (package.root / f"f{index}.txt").write_bytes(b"")
        bundle = package.bundle({})
        self._refused(package.run(bundle), "files")
        assert_clean(package, bundle)

    def test_a_symlinked_directory_that_leaves_the_tree(
        self, package: Package, tmp_path: Path
    ) -> None:
        outside = tmp_path / "outside"
        outside.mkdir()
        (package.root / "linked").symlink_to(outside, target_is_directory=True)
        bundle = package.bundle({"linked/evil.py": "x = 1\n"})
        done = package.run(bundle)
        self._refused(done, "outside")
        assert list(outside.iterdir()) == []
        assert_clean(package, bundle)

    def test_a_symlinked_file_that_leaves_the_tree(
        self, package: Package, tmp_path: Path
    ) -> None:
        target = tmp_path / "target.txt"
        target.write_text("keep")
        (package.root / "link.txt").symlink_to(target)
        bundle = package.bundle({"link.txt": "overwritten"})
        self._refused(package.run(bundle), "outside")
        assert target.read_text() == "keep"

    def test_a_second_run_finds_no_bundle(self, package: Package) -> None:
        bundle = package.bundle({})
        assert exit_code(package.run(bundle)) == 0
        again = package.run(bundle)
        self._refused(again, "bundle")
        stem = bundle.split("/")[1].removesuffix(".bundle")
        assert last_line(again) == f"overlay exit=97 bundle={stem}"
