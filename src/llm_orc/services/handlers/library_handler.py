"""The library: finding it, listing it, showing and copying from it."""

import os
import stat
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from llm_orc.core.config.config_manager import ConfigurationManager
from llm_orc.core.config.library_source import find_library, no_library_message
from llm_orc.mcp.project_context import ProjectContext
from llm_orc.services.handlers.scope import check_write_target, resolve_in_dir

_NO_DESCRIPTION = "No description available"
_CATEGORY_DESCRIPTIONS = {
    "code-analysis": "Code review and security analysis",
    "idea-exploration": "Concept mapping and perspective taking",
    "research-analysis": "Literature review and synthesis",
    "decision-support": "Strategic decisions and risk assessment",
    "problem-decomposition": "System breakdown and root cause analysis",
    "learning-facilitation": "Educational exploration and knowledge building",
}


class LibraryFileExistsError(ValueError):
    """A copy's target is already there and ``overwrite`` was not asked for."""

    def __init__(self, path: Path) -> None:
        super().__init__(f"File already exists: {path}")
        self.name = path.stem


class LibraryHandler:
    """Manages library browsing, showing, copying, and search operations."""

    def __init__(
        self,
        config_manager: ConfigurationManager,
        library_dir: Path | None = None,
    ) -> None:
        """Initialize with config manager and optional library dir."""
        self._config_manager = config_manager
        self._library_dir = library_dir

    def set_project_context(self, ctx: ProjectContext) -> None:
        """Update handler to use new project context."""
        self._config_manager = ctx.config_manager

    def get_library_dir(self) -> Path:
        """Where promotion writes. Reading asks :meth:`_find` instead."""
        if self._library_dir is not None:
            return self._library_dir

        return self._config_manager.library_dir

    def _checkout(self) -> Path:
        """The project's root, or the current directory with no project."""
        local = self._config_manager.local_config_dir
        return local.parent if local else Path.cwd()

    def _find(self) -> Path | None:
        if self._library_dir is not None:
            return self._library_dir
        return find_library(self._checkout())

    def _library(self) -> Path:
        library = self._find()
        if library is None:
            raise ValueError(no_library_message(self._checkout()))
        return library

    async def browse(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Browse library items."""
        browse_type = arguments.get("type", "all")
        category = arguments.get("category")
        library = self._library()
        result: dict[str, list[dict[str, Any]]] = {}

        if browse_type in ("all", "ensembles"):
            result["ensembles"] = [
                _ensemble_row(library, path)
                for path in _ensemble_files(library, category)
            ]

        if browse_type in ("all", "scripts"):
            result["scripts"] = [
                row
                for row in _script_rows(library)
                if not category or row["category"] == category.rstrip("/")
            ]

        return result

    async def categories(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """The folders under ``ensembles/``, each with what to type after its
        name. Opens no file."""
        library = self._library()
        root = library / "ensembles"
        folders = root.iterdir() if root.is_dir() else iter(())
        typed: dict[str, list[str]] = {
            name: []
            for name in sorted(
                folder.name
                for folder in folders
                if folder.is_dir() and not folder.name.startswith(".")
            )
        }
        uncategorized = 0
        for path in _ensemble_files(library):
            category, *rest = path.relative_to(root).parts
            if not rest:
                uncategorized += 1
            elif category in typed:
                source = path.relative_to(library).as_posix()
                typed[category].append(typed_after(category, source))

        return {
            "library": str(library),
            "categories": [
                {
                    "name": name,
                    "description": _CATEGORY_DESCRIPTIONS.get(name),
                    "ensembles": ensembles,
                }
                for name, ensembles in typed.items()
            ],
            "uncategorized": uncategorized,
        }

    async def show(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """One library ensemble, as its file holds it."""
        source = arguments.get("source")
        if not source:
            raise ValueError("source is required")

        path, _ = _resolve_source(self._library(), source, ensemble_only=True)

        return {"source": source, "ensemble": _as_mapping(path.read_bytes(), source)}

    async def copy(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Copy from the library. ``scope: "global"`` writes to the global
        config; otherwise the project, else ``new_project``'s own, else the
        global config. ``ensemble_only`` refuses a source that is not an
        ensemble."""
        source = arguments.get("source")
        if not source:
            raise ValueError("source is required")

        library = self._library()
        source_path, under_ensembles = _resolve_source(
            library, source, ensemble_only=arguments.get("ensemble_only", False)
        )
        content = source_path.read_bytes()
        filename = source_path.name
        if under_ensembles and _is_ensemble_file(source_path):
            name = _as_mapping(content, source).get("name") or source_path.stem
            filename = f"{name}.yaml"

        subdir = "ensembles" if under_ensembles else "scripts"
        target_dir = self._copy_root(arguments) / subdir
        dest_path = resolve_in_dir(
            scope_dir=target_dir,
            filename=arguments.get("destination") or filename,
            scope="local",
            label="Destination",
        )
        check_write_target(
            path=dest_path, scope_dir=target_dir, scope="local", label="Destination"
        )
        if dest_path.exists() and not arguments.get("overwrite", False):
            raise LibraryFileExistsError(dest_path)

        _write_whole(dest_path, content, stat.S_IMODE(source_path.stat().st_mode))

        return {
            "copied": True,
            "source": str(source_path),
            "destination": str(dest_path),
        }

    def _copy_root(self, arguments: dict[str, Any]) -> Path:
        if arguments.get("scope") != "global":
            if self._config_manager.local_config_dir:
                return self._config_manager.local_config_dir
            if new_project := arguments.get("new_project"):
                return Path(new_project) / ".llm-orc"
        return self._config_manager.global_config_dir

    async def search(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Search library content."""
        query = arguments.get("query", "").lower()

        if not query:
            raise ValueError("query is required")

        library = self._library()
        ensemble_results = _search_ensembles(library, query)
        script_results = _search_scripts(library, query)

        return {
            "query": query,
            "results": {
                "ensembles": ensemble_results,
                "scripts": script_results,
            },
            "total": len(ensemble_results) + len(script_results),
        }

    async def info(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Get library information."""
        library = self._find()
        library_dir = library or self.get_library_dir()

        result: dict[str, Any] = {
            "path": str(library_dir),
            "exists": library is not None and library.exists(),
            "ensembles_count": 0,
            "scripts_count": 0,
            "categories": [],
        }

        if library is None:
            return result

        scripts = _script_rows(library)
        result["ensembles_count"] = len(_ensemble_files(library))
        result["scripts_count"] = len(scripts)
        result["categories"] = sorted({script["category"] for script in scripts})

        return result


def typed_after(category: str, source: str) -> str:
    """What to type after ``category/`` for the ensemble at ``source``."""
    folder = PurePosixPath("ensembles", category)
    return PurePosixPath(source).relative_to(folder).with_suffix("").as_posix()


def _is_ensemble_file(path: Path) -> bool:
    """What makes a file under ``ensembles/`` an ensemble."""
    return path.name.endswith(".yaml") and path.is_file()


def _ensemble_files(library: Path, category: str | None = None) -> list[Path]:
    """The library's ensemble files, sorted by name; with ``category``, those
    under that folder of ``ensembles/``."""
    root = library / "ensembles"
    files = sorted(path for path in root.rglob("*") if _is_ensemble_file(path))
    if category:
        files = [
            path
            for path in files
            if path.relative_to(root).parent.is_relative_to(category)
        ]
    return files


def _ensemble_row(library: Path, path: Path) -> dict[str, Any]:
    """A file a run would refuse is listed too, under its file name if need be."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError):
        data = None
    if not isinstance(data, dict):
        data = {}
    return {
        "name": str(data.get("name") or path.stem),
        "description": str(data.get("description") or _NO_DESCRIPTION),
        "path": str(path),
        "source": path.relative_to(library).as_posix(),
    }


def _script_rows(library: Path) -> list[dict[str, Any]]:
    return [
        {"name": path.stem, "category": path.parent.name, "path": str(path)}
        for path in sorted((library / "scripts").rglob("*.py"))
    ]


def _search_ensembles(library: Path, query: str) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for path in _ensemble_files(library):
        row = _ensemble_row(library, path)
        description = row["description"]
        if query in row["name"].lower():
            results.append({**row, "match": "name"})
        elif description != _NO_DESCRIPTION and query in description.lower():
            results.append({**row, "match": "description"})
    return results


def _search_scripts(library: Path, query: str) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for row in _script_rows(library):
        if query in row["name"].lower():
            results.append({**row, "match": "name"})
        elif query in row["category"].lower():
            results.append({**row, "match": "category"})
    return results


def _resolve_source(
    library: Path, source: str, *, ensemble_only: bool
) -> tuple[Path, bool]:
    """The file ``source`` names, and whether it is under ``ensembles/``. Such a
    source may not lead out of that folder, any other not out of the library.
    With ``ensemble_only`` it has to name an ensemble, ``.yaml`` or not."""
    if Path(source).is_absolute() and Path(source).is_relative_to(library):
        source = Path(source).relative_to(library).as_posix()
    parts = PurePosixPath(source).parts
    under_ensembles = parts[:1] == ("ensembles",)
    scope_dir = library / "ensembles" if under_ensembles else library
    filename = PurePosixPath(*parts[1:]).as_posix() if under_ensembles else source

    def inside(name: str) -> Path:
        return resolve_in_dir(
            scope_dir=scope_dir, filename=name, scope="library", label="Source"
        )

    path = inside(filename)
    if not filename.endswith(".yaml") and (ensemble_only or not path.is_file()):
        path = inside(f"{filename}.yaml")
    found = path.is_file()
    if ensemble_only:
        found = under_ensembles and _is_ensemble_file(path)
    if not found:
        raise ValueError(f"Source not found in library: {source}")
    if not path.resolve().is_relative_to(scope_dir.resolve()):
        raise ValueError(
            "Source name is not allowed: it is a link that resolves outside "
            "the 'library' scope directory"
        )
    return path, under_ensembles


def _as_mapping(content: bytes, source: str) -> dict[str, Any]:
    try:
        data = yaml.safe_load(content.decode("utf-8"))
    except (ValueError, yaml.YAMLError) as error:
        raise ValueError(f"Cannot read ensemble {source}: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"Not an ensemble (not a mapping): {source}")
    return data


def _write_whole(path: Path, content: bytes, mode: int) -> None:
    """Stage beside ``path`` and move into place, so no reader sees half a
    file. A link is written through."""
    target = path.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, staged = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        os.chmod(staged, mode)
        os.replace(staged, target)
    finally:
        Path(staged).unlink(missing_ok=True)
