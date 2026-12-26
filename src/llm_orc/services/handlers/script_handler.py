"""Script management handler for MCP server."""

import contextlib
import os
import posixpath
import subprocess
from pathlib import Path
from typing import Any

from llm_orc.agents.script_agent import ScriptAgent
from llm_orc.core.config.config_manager import ConfigurationManager
from llm_orc.core.execution.scripting.agent_runner import reports_failure
from llm_orc.core.execution.scripting.resolver import (
    ScriptNotFoundError,
    ScriptResolver,
)
from llm_orc.core.execution.utils import resolve_agent_timeout
from llm_orc.mcp.project_context import ProjectContext
from llm_orc.services.handlers.scope import (
    NotFoundInScopeError,
    Scope,
    check_write_target,
    not_in_scope,
    parse_scope,
    resolve_in_dir,
)


def _template(name: str, template: str) -> str:
    """The source of a new script."""
    if template == "extraction":
        return f'''"""Extraction script: {name}

Extracts structured data from input text.
"""

import json
import sys


def extract(text: str) -> dict:
    """Extract data from text."""
    # TODO: Implement extraction logic
    return {{"input_length": len(text)}}


if __name__ == "__main__":
    input_text = sys.stdin.read()
    result = extract(input_text)
    print(json.dumps(result))
'''
    return f'''"""Primitive script: {name}

Process input and produce output.
"""

import sys


def process(text: str) -> str:
    """Process input text."""
    # TODO: Implement processing logic
    return text


if __name__ == "__main__":
    input_text = sys.stdin.read()
    result = process(input_text)
    print(result)
'''


def _required_name(arguments: dict[str, Any]) -> str:
    name = arguments.get("name")
    if not name:
        raise ValueError("name is required")
    return str(name)


def _check_name(name: str) -> None:
    """Refuse a name the list could never show."""
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        reason = (
            "it could resolve outside the scripts folders; a terminal takes "
            "any path, with llm-orc scripts test"
        )
    elif any(part.startswith("__") for part in path.parts):
        reason = "a leading __ keeps a file private"
    elif not name.endswith(ScriptResolver.SCRIPT_EXTENSIONS):
        endings = ", ".join(ScriptResolver.SCRIPT_EXTENSIONS)
        reason = f"it must end in one of {endings}"
    else:
        return
    raise ValueError(f"Script name is not allowed: {reason}")


class ScriptHandler:
    """Manages primitive script operations."""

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

    def _get_scripts_dir(self) -> Path:
        """The project's scripts folder, where scripts are created and deleted."""
        if self._config_manager is not None:
            local_config_dir = self._config_manager.local_config_dir
            if local_config_dir is not None:
                return local_config_dir / "scripts"
        if self._project_path is not None:
            return self._project_path / ".llm-orc" / "scripts"
        return Path.cwd() / ".llm-orc" / "scripts"

    def _global_scripts_dir(self) -> Path:
        if self._config_manager is None:
            raise ValueError("scope 'global' needs a configuration manager")
        return self._config_manager.global_config_dir / "scripts"

    def _dir_for_scope(self, scope: Scope) -> Path | None:
        """Write directory for one scope; None when the project has none."""
        if scope == "global":
            return self._global_scripts_dir()
        if (
            self._config_manager is not None
            and self._config_manager.local_config_dir is None
        ):
            return None
        return self._get_scripts_dir()

    def _resolver(self) -> ScriptResolver:
        """A new one each call, so no answer is from before a create, a delete
        or a change of project."""
        return ScriptResolver(project_dir=self._project_path)

    def _not_found(self, name: str) -> NotFoundInScopeError:
        """What every door says of a name that finds nothing. The home folder
        can silently be the project, so it says where the search started."""
        message = f"Script not found: {name}"
        if not os.path.isabs(name):
            message += f" (searched from {self._resolver().base_dir()})"
        return NotFoundInScopeError(message)

    async def list_scripts(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """The scripts a caller may open, under the names a run takes."""
        category = (arguments.get("category") or "").rstrip("/")
        return {
            "scripts": [
                {
                    "name": script.name,
                    "category": posixpath.dirname(script.name),
                    "path": script.path,
                    "scope": script.scope,
                }
                for script in self._resolver().list_scripts()
                if not category or script.name.startswith(f"{category}/")
            ]
        }

    def _located(self, name: str) -> tuple[str, str | None]:
        """The file a run finds for ``name``, and its scope."""
        try:
            return self._resolver().locate(name)
        except ScriptNotFoundError as e:
            raise self._not_found(name) from e
        except OSError as e:
            raise ValueError(
                "Script name is not allowed: the file system cannot take it "
                f"({e.strerror})"
            ) from e

    def _open(self, name: str) -> str:
        """The file ``name`` opens: the one a run finds, when it is in a
        scripts folder."""
        _check_name(name)
        path, scope = self._located(name)
        if scope is None:
            raise ValueError(
                f"Script '{name}' is outside the scripts folders; test it in a "
                "terminal with llm-orc scripts test"
            )
        return path

    async def get_script(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Get script details."""
        name = _required_name(arguments)
        path = self._open(name)
        try:
            source = Path(path).read_text(encoding="utf-8")
        except UnicodeDecodeError as e:
            raise ValueError(f"Script '{name}' is not UTF-8 text") from e
        return {
            "name": name,
            "path": path,
            "description": self._extract_docstring(source),
            "source": source,
        }

    def _extract_docstring(self, content: str) -> str:
        """Extract module docstring from Python source code."""
        lines = content.split("\n")
        in_docstring = False
        docstring_lines: list[str] = []

        for line in lines:
            if '"""' in line or "'''" in line:
                if in_docstring:
                    break
                in_docstring = True
                if line.count('"""') == 2 or line.count("'''") == 2:
                    return self._strip_docstring_quotes(line.strip())
            elif in_docstring:
                docstring_lines.append(line)

        if docstring_lines:
            return "\n".join(docstring_lines).strip()
        return ""

    def _strip_docstring_quotes(self, text: str) -> str:
        """Remove docstring quote marks from text."""
        for quote in ('"""', "'''"):
            if text.startswith(quote):
                text = text[3:]
            if text.endswith(quote):
                text = text[:-3]
        return text.strip()

    async def test_script(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Run a script the list can show, as a run would."""
        path = self._open(_required_name(arguments))
        return await self._test(
            path, arguments.get("input") or "", arguments.get("parameters") or {}
        )

    async def run_script_test(
        self, name: str, input_data: str, parameters: dict[str, Any]
    ) -> dict[str, Any]:
        """Run any script a run would start for ``name``, an absolute path or
        one outside the scripts folders included."""
        resolver = self._resolver()
        try:
            path, is_file = resolver.resolve_and_classify(name)
        except ScriptNotFoundError as e:
            raise self._not_found(name) from e
        if not is_file:
            raise ValueError(
                f"'{name}' is not a file under {resolver.base_dir()}; a run "
                "would treat it as shell text"
            )
        return await self._test(path, input_data, parameters)

    async def _test(
        self, path: str, input_data: str, parameters: dict[str, Any]
    ) -> dict[str, Any]:
        """Start the file as a run starts a first agent's script, and answer
        with what it wrote and a run's verdict on it."""
        config_manager = self._config_manager or ConfigurationManager(
            project_dir=self._project_path, provision=False
        )
        timeout = resolve_agent_timeout({}, config_manager.load_performance_config())
        try:
            agent = ScriptAgent(
                "test",
                {
                    "script": path,
                    "parameters": parameters,
                    "timeout_seconds": timeout,
                },
                project_dir=self._project_path,
            )
            done = await agent.run_file(agent.start_file(path, input_data))
        except subprocess.CalledProcessError as e:
            done = subprocess.CompletedProcess(e.cmd, e.returncode, e.stdout, e.stderr)
        except subprocess.TimeoutExpired:
            error = f"Script timed out after {timeout} seconds"
            return {"success": False, "path": path, "error": error}
        except (OSError, ValueError) as e:
            return {"success": False, "path": path, "error": str(e)}
        return {
            "success": done.returncode == 0
            and not reports_failure(done.stdout.strip()),
            "path": path,
            "stdout": done.stdout,
            "stderr": done.stderr,
            "return_code": done.returncode,
        }

    async def create_script(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Create a new script."""
        name = _required_name(arguments)
        template = arguments.get("template", "basic")

        scope = parse_scope(arguments)
        scripts_dir = self._dir_for_scope(scope)
        if scripts_dir is None:
            global_scripts = self._global_scripts_dir()
            raise ValueError(
                "No project directory (.llm-orc) here; pass scope: global to "
                f"write under {global_scripts}, or run llm-orc config init"
            )
        resolver = self._resolver()
        made = resolver.unprefixed(name)
        resolve_in_dir(
            scope_dir=scripts_dir, filename=name, scope=scope, label="Script"
        )
        script_file = resolve_in_dir(
            scope_dir=scripts_dir, filename=made, scope=scope, label="Script"
        )
        check_write_target(
            path=script_file, scope_dir=scripts_dir, scope=scope, label="Script"
        )
        _check_name(name)
        if not name.endswith(".py"):
            raise ValueError(
                "Script name is not allowed: create_script writes Python, so it "
                "must end in .py"
            )
        found = resolver.find_in(name, scripts_dir) or resolver.find_in(
            made, scripts_dir
        )
        if found is not None:
            raise ValueError(f"Script '{name}' already exists: {found}")

        content = _template(script_file.stem, template)
        try:
            script_file.parent.mkdir(parents=True, exist_ok=True)
            script_file.write_text(content)
        except OSError as e:
            raise ValueError(
                "Script name is not allowed: the file system cannot take it "
                f"({e.strerror})"
            ) from e

        return {
            "created": True,
            "path": str(script_file),
            "template": template,
            "scope": scope,
        }

    async def delete_script(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Delete a script."""
        name = _required_name(arguments)
        if not arguments.get("confirm", False):
            raise ValueError("Confirmation required to delete script")

        scope = parse_scope(arguments)
        script_file = self._file_to_delete(name, scope)
        script_file.unlink()

        return {"deleted": True, "name": name, "path": str(script_file)}

    def _file_to_delete(self, name: str, scope: Scope) -> Path:
        """The name's file in the scope's own folder, else a run's file of that scope.
        The folder is first: a run's scope follows links, so it is not the folder."""
        scripts_dir = self._dir_for_scope(scope)
        if scripts_dir is not None:
            resolve_in_dir(
                scope_dir=scripts_dir, filename=name, scope=scope, label="Script"
            )
        _check_name(name)
        if scripts_dir is not None:
            own = self._resolver().find_in(name, scripts_dir)
            if own is not None and os.path.isfile(own):
                return resolve_in_dir(
                    scope_dir=scripts_dir,
                    filename=os.path.abspath(own),
                    scope=scope,
                    label="Script",
                )
        path, tier = self._located(name)
        if tier is None:
            raise ValueError(
                f"Script '{name}' is not in scope '{scope}'; "
                f"a run finds it outside the scripts folders at {path}"
            )
        if tier != scope:
            raise not_in_scope("Script", name, scope, tier, path)
        if scripts_dir is not None:
            # Refused only when the run's project is not the one here, and then
            # the message below says what to do about it.
            with contextlib.suppress(ValueError):
                return resolve_in_dir(
                    scope_dir=scripts_dir,
                    filename=os.path.abspath(path),
                    scope=scope,
                    label="Script",
                )
        raise ValueError(
            f"Script '{name}' is at {path}, in a project directory made "
            "after llm-orc started; restart llm-orc to delete it"
        )
