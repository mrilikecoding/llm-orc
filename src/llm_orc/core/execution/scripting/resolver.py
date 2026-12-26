"""Script resolution and discovery for script agents."""

import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llm_orc.core.config.config_manager import (
    discover_local_config_dir,
    resolve_global_config_dir,
)
from llm_orc.core.config.packaged import packaged_serving_project_dir


class ScriptNotFoundError(FileNotFoundError):
    """Custom exception for script resolution errors with helpful guidance."""

    def __init__(self, script_ref: str, is_primitive: bool = False) -> None:
        """Initialize with script reference and guidance."""
        self.script_ref = script_ref
        self.is_primitive = is_primitive

        if is_primitive and script_ref.startswith("primitives/"):
            message = (
                f"Primitive script '{script_ref}' not found. "
                f"Primitives are included in the llm-orc package.\n"
                f"  1. Ensure llm-orc is installed: pip install -e .\n"
                f"  2. Or create a local implementation at "
                f".llm-orc/scripts/{script_ref}\n"
                f"  3. For tests, use TestPrimitiveFactory fixtures"
            )
        else:
            # Basic error message for non-primitive scripts
            message = f"Script not found: {script_ref}"

        super().__init__(message)


def _script_command(script_path: str) -> list[str]:
    """The argv for running ``script_path``: python scripts go through
    the interpreter running llm-orc, everything else runs as-is."""
    if Path(script_path).suffix.lower() in (".py", ".python"):
        if sys.executable and not getattr(sys, "frozen", False):
            return [sys.executable, script_path]
        return ["python3", script_path]
    return [script_path]


@dataclass(frozen=True)
class _SearchFolder:
    """One folder a run searches. ``scope`` is set when it is a scripts folder,
    whose files a caller may list and open; ``listed`` is the part of it that
    is one, when that is not the whole."""

    path: Path
    scope: str | None = None
    listed: str = ""

    @property
    def scripts(self) -> Path:
        return self.path / self.listed


@dataclass(frozen=True)
class ListedScript:
    """A script by the name an ensemble writes, the file a run finds for it,
    and where that file is."""

    name: str
    path: str
    scope: str


class ScriptResolver:
    """Resolves script references to executable paths with library support."""

    # Supported script file extensions
    SCRIPT_EXTENSIONS = (".py", ".sh", ".bash", ".js", ".rb")

    # Standard directory names
    SCRIPTS_DIR = "scripts"
    LLM_ORC_DIR = ".llm-orc"
    LIBRARY_DIR = "llm-orchestra-library"
    PRIMITIVES_DIR = "primitives"

    def __init__(
        self,
        search_paths: list[str] | None = None,
        project_dir: Path | None = None,
        run_dir: Path | None = None,
    ) -> None:
        """Initialize the script resolver with optional custom search paths."""
        self._cache: dict[str, str] = {}
        self._custom_search_paths = search_paths
        self._project_dir = project_dir
        self._run_dir = run_dir

    def base_dir(self) -> Path:
        """The folder names start from: the project given, else the nearest
        folder upwards that holds ``.llm-orc``, else the current one."""
        if self._project_dir is not None:
            return self._project_dir
        local = discover_local_config_dir()
        return local.parent if local is not None else Path(os.getcwd())

    def _get_search_paths(self) -> list[str]:
        """The folders a run searches, first first."""
        if self._custom_search_paths:
            return self._custom_search_paths
        return [str(folder.path) for folder in self._search_folders(self.base_dir())]

    def _search_folders(self, base: Path) -> list[_SearchFolder]:
        """The one-run layer (Arc 4), the BDD tests' primitives, the project,
        the installed package's primitives, the library submodule, the global
        scripts, then the packaged serving project (#196)."""
        folders: list[_SearchFolder] = []

        if self._run_dir is not None:
            folders += [
                _SearchFolder(self._run_dir / self.SCRIPTS_DIR),
                _SearchFolder(self._run_dir),
            ]

        test_primitives_dir = os.environ.get("LLM_ORC_TEST_PRIMITIVES_DIR")
        if test_primitives_dir:
            folders.append(_SearchFolder(Path(test_primitives_dir), "packaged"))

        folders += [
            _SearchFolder(base / self.LLM_ORC_DIR / self.SCRIPTS_DIR, "project"),
            _SearchFolder(base / self.LLM_ORC_DIR),
            _SearchFolder(base),
        ]

        # The parent of the primitives/ dir, so that refs like
        # "primitives/user_interaction/get_user_input.py" resolve.
        package = Path(__file__).resolve().parents[3]
        if (package / self.PRIMITIVES_DIR).exists():
            folders.append(_SearchFolder(package, "packaged", self.PRIMITIVES_DIR))

        library = base / self.LIBRARY_DIR
        if library.exists():
            folders += [
                _SearchFolder(library / self.SCRIPTS_DIR, "library"),
                _SearchFolder(library / self.PRIMITIVES_DIR / "python"),
                _SearchFolder(library / self.PRIMITIVES_DIR),
                _SearchFolder(library),
            ]

        global_scripts = resolve_global_config_dir() / self.SCRIPTS_DIR
        if global_scripts.exists():
            folders.append(_SearchFolder(global_scripts, "global"))

        # The lowest tier. In a checkout it is the project's own dot-dir,
        # already searched.
        packaged = packaged_serving_project_dir()
        if (
            packaged is not None
            and packaged.resolve() != (base / self.LLM_ORC_DIR).resolve()
        ):
            folders += [
                _SearchFolder(packaged / self.SCRIPTS_DIR, "packaged"),
                _SearchFolder(packaged),
            ]

        return folders

    def resolve_script_path(self, script_ref: str) -> str:
        """Resolve script reference to executable path or inline content.

        Args:
            script_ref: Script reference - can be:
                - Relative path from search paths (e.g., "primitives/user_input.py")
                - Absolute path (e.g., "/usr/local/bin/analyzer")
                - Inline script content (backward compatibility)

        Returns:
            Resolved script path or inline content

        Raises:
            ScriptNotFoundError: If script file doesn't exist with helpful guidance
        """
        # Check cache first
        if script_ref in self._cache:
            return self._cache[script_ref]

        resolved = self._resolve_uncached(script_ref)
        self._cache[script_ref] = resolved
        return resolved

    def has_path_syntax(self, script_ref: str) -> bool:
        """Whether a reference LOOKS like a path: a separator or a
        ``SCRIPT_EXTENSIONS`` suffix.

        No separate absolute-path check: every absolute path contains a
        separator on either platform, so one would be dead. Review round 3
        caught its removal surviving the whole suite, which is what dead
        defensive code looks like from the outside.
        """
        return (
            "/" in script_ref
            or "\\" in script_ref
            or script_ref.endswith(self.SCRIPT_EXTENSIONS)
        )

    def resolve_and_classify(self, script_ref: str) -> tuple[str, bool]:
        """The file or shell text ``script_ref`` stands for, and which it is.

        One call answers both from one look at the disk, so a caller cannot
        resolve a file and then, finding it gone, run its name as shell text
        (#177).

        Returns:
            ``(resolved, is_file)``. A bare name (no separator, no script
            ending) is a file of that name in the base folder, given as its
            full path so that no ``PATH`` search can pick another program, else
            shell text.

        Raises:
            ScriptNotFoundError: for an absolute or path-syntax reference
                that is not found.
        """
        if os.path.isabs(script_ref):
            path = Path(script_ref)
            if path.exists():
                return str(path), True
            raise ScriptNotFoundError(script_ref)

        if self.has_path_syntax(script_ref):
            # Path syntax never falls back to inline (trap 3): the search
            # itself is the one observation, since each candidate is
            # necessarily probed with `.exists()` to find it. Every
            # candidate is built from a search directory, so it already
            # carries a separator -- no anchoring needed here.
            resolved = self._try_resolve_with_search_paths(script_ref)
            if resolved:
                return resolved, True
            is_primitive = script_ref.startswith("primitives/")
            raise ScriptNotFoundError(script_ref, is_primitive=is_primitive)

        # os.path.exists, which answers False for text too long to be a file
        # name. An empty name would be the folder itself.
        if script_ref:
            bare = os.path.abspath(self.base_dir() / script_ref)
            if os.path.exists(bare):
                return bare, True
        return script_ref, False

    def _resolve_uncached(self, script_ref: str) -> str:
        """Resolve script reference without using cache."""
        resolved, _ = self.resolve_and_classify(script_ref)
        return resolved

    @staticmethod
    def underscored(script_ref: str) -> str:
        """The hyphen-to-underscore form the search also tries."""
        return script_ref.replace("-", "_")

    @classmethod
    def unprefixed(cls, script_ref: str) -> str:
        """``script_ref`` without a leading ``scripts/``, a form the
        search also tries."""
        return script_ref.removeprefix(f"{cls.SCRIPTS_DIR}/")

    def _try_resolve_with_search_paths(self, script_ref: str) -> str | None:
        """Try to resolve script using library-aware search paths.

        Args:
            script_ref: Relative script reference

        Returns:
            Resolved path or None if not found
        """
        return self._search(script_ref, self._get_search_paths())

    def _search(self, script_ref: str, search_paths: list[str]) -> str | None:
        for search_path in search_paths:
            search_dir = Path(search_path)

            # Try direct path in search directory
            candidate = search_dir / script_ref
            if candidate.exists():
                return str(candidate)

            # Try hyphen-to-underscore normalization
            normalized_ref = self.underscored(script_ref)
            if normalized_ref != script_ref:
                candidate_norm = search_dir / normalized_ref
                if candidate_norm.exists():
                    return str(candidate_norm)

            # Try without "scripts/" prefix for backward compatibility
            unprefixed_ref = self.unprefixed(script_ref)
            if unprefixed_ref != script_ref:
                candidate_no_prefix = search_dir / unprefixed_ref
                if candidate_no_prefix.exists():
                    return str(candidate_no_prefix)

        return None

    def clear_cache(self) -> None:
        """Clear the resolution cache."""
        self._cache.clear()

    def list_scripts(self) -> list[ListedScript]:
        """Every script in the scripts folders, each with the file a run finds
        for its name. A name a run answers with a file outside those folders is
        left out."""
        folders = self._search_folders(self.base_dir())
        scripts = self._scripts_folders(folders)
        names = dict.fromkeys(
            name for folder in folders for name in self._names_in(folder)
        )
        rows = []
        for name in names:
            found = self._search(name, [str(folder.path) for folder in folders])
            if found is None or not os.path.isfile(found):
                continue
            scope = self._scope_of(found, scripts)
            if scope is not None:
                rows.append(ListedScript(name, found, scope))
        return rows

    def locate(self, name: str) -> tuple[str, str | None]:
        """The file a run finds for ``name``, a relative path with a script
        ending, and its scope: None when it is in no scripts folder.

        Raises:
            ScriptNotFoundError: when a run finds nothing.
        """
        folders = self._search_folders(self.base_dir())
        found = self._search(name, [str(folder.path) for folder in folders])
        if found is None or not os.path.isfile(found):
            raise ScriptNotFoundError(name)
        return found, self._scope_of(found, self._scripts_folders(folders))

    def _names_in(self, folder: _SearchFolder) -> Iterator[str]:
        """The names of the scripts below a scripts folder. ``os.walk`` does
        not go into a linked folder."""
        if folder.scope is None:
            return
        for directory, subfolders, files in os.walk(folder.scripts):
            subfolders[:] = sorted(d for d in subfolders if not d.startswith("__"))
            for file in sorted(files):
                if file.endswith(self.SCRIPT_EXTENSIONS) and not file.startswith("__"):
                    yield Path(directory, file).relative_to(folder.path).as_posix()

    @staticmethod
    def _scripts_folders(folders: list[_SearchFolder]) -> list[tuple[Path, str]]:
        return [
            (folder.scripts.resolve(), folder.scope)
            for folder in folders
            if folder.scope is not None and folder.scripts.is_dir()
        ]

    @staticmethod
    def _scope_of(path: str, scripts: list[tuple[Path, str]]) -> str | None:
        """The scope of the scripts folder that holds ``path``'s folder, links
        followed. A script that is itself a link counts where it is."""
        parent = Path(path).parent.resolve()
        return next(
            (scope for root, scope in scripts if parent.is_relative_to(root)), None
        )

    def get_script_info(self, script_name: str) -> dict[str, str | list[str]] | None:
        """Get information about a specific script.

        Args:
            script_name: Name of the script

        Returns:
            Script information dictionary or None if not found
        """
        try:
            script_path = self.resolve_script_path(script_name)
            if not os.path.exists(script_path):
                return None

            return {
                "name": script_name,
                "path": script_path,
                "description": f"Script at {script_path}",
                "parameters": [],  # Basic implementation
            }
        except (FileNotFoundError, ScriptNotFoundError):
            return None

    def test_script(
        self,
        script_name: str,
        parameters: dict[str, str],
        timeout: int = 30,
    ) -> dict[str, Any]:
        """Test script execution with given parameters.

        Args:
            script_name: Name of the script to test
            parameters: Dictionary of parameters for the script
            timeout: Maximum execution time in seconds

        Returns:
            Dictionary with execution results
        """

        try:
            script_path = self.resolve_script_path(script_name)
            start_time = time.time()

            # Prepare environment with parameters as JSON
            env = os.environ.copy()
            env["SCRIPT_PARAMS"] = json.dumps(parameters)

            # Execute script. A .py script runs under llm-orc's own
            # interpreter, matching the engine (#154): running it bare
            # relied on the shebang plus the exec bit, so any script
            # checked in as mode 644 (every serving script) failed with
            # Permission denied, and one that did run resolved python
            # through PATH — the same fragility, in the command users
            # reach for to debug a script.
            result = subprocess.run(
                _script_command(script_path),
                capture_output=True,
                text=True,
                env=env,
                timeout=timeout,
            )

            end_time = time.time()
            duration_ms = int((end_time - start_time) * 1000)

            if result.returncode == 0:
                return {
                    "success": True,
                    "output": result.stdout.strip(),
                    "duration_ms": duration_ms,
                }
            else:
                return {
                    "success": False,
                    "output": result.stdout.strip(),
                    "error": result.stderr.strip(),
                    "duration_ms": duration_ms,
                }

        except (FileNotFoundError, ScriptNotFoundError):
            return {
                "success": False,
                "output": "",
                "error": f"Script '{script_name}' not found",
                "duration_ms": 0,
            }
        except subprocess.TimeoutExpired:
            timeout_ms = timeout * 1000
            return {
                "success": False,
                "output": "",
                "error": "Script execution timed out",
                "duration_ms": timeout_ms,
            }
        except Exception as e:
            return {
                "success": False,
                "output": "",
                "error": str(e),
                "duration_ms": 0,
            }
