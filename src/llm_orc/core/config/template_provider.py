"""Template content providers: the protocol, and the library's."""

from __future__ import annotations

import contextlib
import shutil
from pathlib import Path
from typing import Protocol

from llm_orc.core.config.library_source import find_library


class TemplateProvider(Protocol):
    """Supplies template file content to the configuration layer."""

    def get_template_content(self, template_name: str) -> str:
        """Return the text content of a named template.

        Args:
            template_name: File name (with or without .yaml extension).

        Raises:
            FileNotFoundError: If the template cannot be located.
        """
        ...

    def copy_profile_templates(self, target_dir: Path) -> None:
        """Copy profile templates into *target_dir* (idempotent).

        Args:
            target_dir: Destination directory for profile YAML files.
        """
        ...


class LibraryTemplateProvider:
    """Templates from the library. It is built before any project is known, so
    the checkout it looks for is the current directory's."""

    def get_template_content(self, template_name: str) -> str:
        if not template_name.endswith(".yaml"):
            template_name += ".yaml"
        library = find_library(Path.cwd())
        if library is not None:
            with contextlib.suppress(OSError):
                return (library / "templates" / template_name).read_text(
                    encoding="utf-8"
                )
        raise FileNotFoundError(f"Template not found: {template_name}")

    def copy_profile_templates(self, target_dir: Path) -> None:
        # Setup goes on without the templates it cannot copy.
        with contextlib.suppress(OSError):
            target_dir.mkdir(parents=True, exist_ok=True)
            library = find_library(Path.cwd())
            if library is None:
                return
            for template in (library / "profiles").glob("*.yaml"):
                if not (target_dir / template.name).exists():
                    shutil.copy2(template, target_dir / template.name)
