"""Template content providers: the protocol, and the library's."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import requests

from llm_orc.core.config.library_source import get_library_source_config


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
    """Templates and profile templates from the library."""

    def get_template_content(self, template_name: str) -> str:
        """Return template content from the library source.

        Args:
            template_name: File name (with or without .yaml extension).

        Raises:
            FileNotFoundError: If the template cannot be located.
        """
        return get_template_content(template_name)

    def copy_profile_templates(self, target_dir: Path) -> None:
        """Copy profile templates into *target_dir* (idempotent).

        Args:
            target_dir: Destination directory for profile YAML files.
        """
        copy_profile_templates(target_dir)


def get_template_content(template_name: str) -> str:
    """Fetch template content from local or remote source."""
    source_type, source_path = get_library_source_config()

    if source_type == "local" and source_path:
        return _get_local_template_content(template_name, Path(source_path))
    if source_type == "remote":
        return _get_remote_template_content(template_name)
    # No library resolved anywhere (#172 F4): nothing to fetch.
    raise FileNotFoundError(f"Template not found: {template_name}")


def _get_local_template_content(template_name: str, library_path: Path) -> str:
    """Fetch template content from local library directory."""
    # Ensure template has .yaml extension if not already present
    if not template_name.endswith(".yaml"):
        template_name += ".yaml"

    template_path = library_path / "templates" / template_name

    try:
        with open(template_path, encoding="utf-8") as f:
            return f.read()
    except OSError as e:
        raise FileNotFoundError(f"Template not found: {template_name}") from e


def _get_remote_template_content(template_name: str) -> str:
    """Fetch template content from remote GitHub repository."""
    base_url = (
        "https://raw.githubusercontent.com/mrilikecoding/llm-orchestra-library/main"
    )

    # Ensure template has .yaml extension if not already present
    if not template_name.endswith(".yaml"):
        template_name += ".yaml"

    url = f"{base_url}/templates/{template_name}"

    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return response.text
    except requests.RequestException as e:
        raise FileNotFoundError(f"Template not found: {template_name}") from e


def copy_profile_templates(target_profiles_dir: Path) -> None:
    """Copy profile templates from local or remote library source."""
    source_type, source_path = get_library_source_config()

    try:
        target_profiles_dir.mkdir(parents=True, exist_ok=True)

        if source_type == "local" and source_path:
            _copy_local_profile_templates(Path(source_path), target_profiles_dir)
        elif source_type == "remote":
            _copy_remote_profile_templates(target_profiles_dir)
        # else: no library resolved anywhere (#172 F4) — nothing to copy
    except (OSError, requests.RequestException):
        # If we can't access source, fail silently
        pass


def _copy_local_profile_templates(
    library_path: Path, target_profiles_dir: Path
) -> None:
    """Copy profile templates from local library directory."""
    source_profiles_dir = library_path / "profiles"
    if not source_profiles_dir.exists():
        return

    # Copy each YAML profile template
    for yaml_file in source_profiles_dir.glob("*.yaml"):
        target_file = target_profiles_dir / yaml_file.name
        # Skip if file already exists (idempotent)
        if not target_file.exists():
            import shutil

            shutil.copy2(yaml_file, target_file)


def _copy_remote_profile_templates(target_profiles_dir: Path) -> None:
    """Copy profile templates from remote GitHub repository."""
    base_api_url = (
        "https://api.github.com/repos/mrilikecoding/llm-orchestra-library/contents"
    )
    base_raw_url = (
        "https://raw.githubusercontent.com/mrilikecoding/llm-orchestra-library/main"
    )

    # Get list of profile templates from GitHub API
    profiles_response = requests.get(f"{base_api_url}/profiles", timeout=10)
    profiles_response.raise_for_status()

    files = profiles_response.json()

    # Download each YAML profile template
    for file_info in files:
        if file_info["name"].endswith(".yaml"):
            _download_profile_template(
                file_info["name"], base_raw_url, target_profiles_dir
            )


def _download_profile_template(
    filename: str, base_raw_url: str, target_profiles_dir: Path
) -> None:
    """Download and save a single profile template file."""
    profile_file = target_profiles_dir / filename

    # Skip if file already exists (idempotent)
    if profile_file.exists():
        return

    profile_response = requests.get(f"{base_raw_url}/profiles/{filename}", timeout=10)
    profile_response.raise_for_status()

    with open(profile_file, "w", encoding="utf-8") as f:
        f.write(profile_response.text)
