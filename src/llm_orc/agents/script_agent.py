"""Script-based agent execution for hybrid LLM/script workflows."""

import asyncio
import json
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llm_orc.core.config.config_manager import ConfigurationManager
from llm_orc.core.config.state import PYCACHE_DIRNAME, resolve_state_dir
from llm_orc.core.execution.scripting.resolver import ScriptResolver
from llm_orc.schemas.script_agent import ScriptAgentInput, ScriptAgentOutput

# Script subprocesses run on their OWN pool (#158). They previously ran
# inline in `async def`, blocking the event loop for the whole life of the
# child: agents the engine gathers ran serially (4 x 1s measured at 4.15s)
# and any model-backed agent awaiting in the same loop stalled with them.
#
# Dedicated rather than the default executor so script agents do not
# compete with the Gemini SDK, the Claude CLI subprocess, the interactive
# path's `input()`, and the serve's trace flushes. That also means
# `asyncio.to_thread` is NOT usable here: it is hardcoded to
# `run_in_executor(None, ...)` and would silently land in the default pool.
SCRIPT_POOL_SIZE = min(32, (os.cpu_count() or 1) + 4)
SCRIPT_POOL_THREAD_PREFIX = "llm-orc-script"
SCRIPT_POOL = ThreadPoolExecutor(
    max_workers=SCRIPT_POOL_SIZE, thread_name_prefix=SCRIPT_POOL_THREAD_PREFIX
)


class _Child:
    """The one script subprocess a ``_run_subprocess`` call starts.

    The worker thread and the cancelling coroutine meet here. The lock
    makes "cancel before the child exists" and "start the child" mutually
    exclusive: whichever comes second sees the other's mark.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancelled = False
        self._process: subprocess.Popen[str] | None = None

    def start(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        """Start the child in its own session, or None once cancelled."""
        with self._lock:
            if self._cancelled:
                return None
            self._process = subprocess.Popen(  # nosec B603 B602
                *args, start_new_session=True, **kwargs
            )
            return self._process

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            if self._process is not None and self._process.returncode is None:
                _kill_group(self._process)


def _kill_group(process: subprocess.Popen[str]) -> None:
    """Kill the child and everything it started (it leads its own group).

    A reaped child's pid is free to be reused, so it is never signalled.
    ``returncode`` is set only by a reap, and only the worker thread reaps.
    """
    if process.returncode is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        process.kill()


def _run_child(
    child: _Child, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> subprocess.CompletedProcess[str] | None:
    """``subprocess.run``'s contract, on a child the caller can kill.

    ``input``, ``capture_output``, ``timeout`` and ``check`` behave as in
    ``subprocess.run``, including the exceptions and their attributes. A
    timeout kills the child's whole group. Returns None when the call was
    cancelled before the child started.
    """
    options = dict(kwargs)
    stdin_data = options.pop("input", None)
    timeout = options.pop("timeout", None)
    check = options.pop("check", False)
    if options.pop("capture_output", False):
        options["stdout"] = options["stderr"] = subprocess.PIPE
    if stdin_data is not None:
        options["stdin"] = subprocess.PIPE
    process = child.start(args, options)
    if process is None:
        return None
    with process:
        try:
            stdout, stderr = process.communicate(stdin_data, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            _kill_group(process)
            # Reap, as subprocess.run does; reading to EOF would wait on a
            # descendant outside the group that holds the pipes.
            process.wait()
            raise subprocess.TimeoutExpired(
                process.args, timeout, output=exc.output, stderr=exc.stderr
            ) from exc
        except BaseException:
            _kill_group(process)
            raise
        returncode = process.poll()
    if check and returncode:
        raise subprocess.CalledProcessError(
            returncode, process.args, output=stdout, stderr=stderr
        )
    return subprocess.CompletedProcess(process.args, returncode or 0, stdout, stderr)


_CANCEL_GRACE_SECONDS = 1.0


async def _run_subprocess(
    *args: Any, **kwargs: Any
) -> subprocess.CompletedProcess[str]:
    """Run a script subprocess on the script pool without blocking the loop.

    Exceptions propagate exactly as ``subprocess.run`` raises them, which
    is what keeps ``ScriptAgent.execute``'s TimeoutExpired/CalledProcessError
    envelopes intact. The child leads its own process group. When the
    awaiting task is cancelled the group is killed and the worker thread is
    awaited for up to a second. If a descendant outside the group still
    holds the pipes, the cancellation propagates anyway; the worker, the
    only code that reaps the child, finishes on its own when the holder
    lets go or the script's timeout fires, and its result is discarded.
    Until then the killed child is a zombie, which keeps its pid unusable
    and cannot write.
    """
    loop = asyncio.get_running_loop()
    child = _Child()
    future = SCRIPT_POOL.submit(_run_child, child, args, kwargs)
    waiting = asyncio.wrap_future(future, loop=loop)
    try:
        result = await asyncio.shield(waiting)
    except asyncio.CancelledError:
        child.cancel()
        future.cancel()
        # Whatever the worker ends with belongs to a cancelled call: consume
        # it so a late failure is not logged, and never hand it to anyone.
        waiting.add_done_callback(lambda done: done.cancelled() or done.exception())
        deadline = loop.time() + _CANCEL_GRACE_SECONDS
        while not waiting.done() and loop.time() < deadline:
            try:
                await asyncio.wait([waiting], timeout=deadline - loop.time())
            except asyncio.CancelledError:
                continue
        raise
    if result is None:
        raise asyncio.CancelledError
    return result


def _bytecode_environment(
    project_dir: Path | None, run_dir: Path | None = None
) -> dict[str, str]:
    """Send a script's bytecode to the state dir, never beside the script.

    A serving script imports its sibling ``_helpers``; run in place, the
    interpreter would write ``__pycache__`` under the read-only packaged
    tier (#196). Every subprocess environment in this module starts from
    ``self.environment``, so setting it here covers every run path. A run
    with a layer keeps it under the run directory, whatever the
    environment says: any other prefix would outlive the run (Arc 4).
    Without a layer a caller's own ``PYTHONPYCACHEPREFIX`` wins.
    """
    if run_dir is not None:
        return {"PYTHONPYCACHEPREFIX": str(run_dir / PYCACHE_DIRNAME)}
    if "PYTHONPYCACHEPREFIX" in os.environ:
        return {}
    local = ConfigurationManager(
        project_dir=project_dir, provision=False
    ).local_config_dir
    prefix = resolve_state_dir(local) / PYCACHE_DIRNAME
    return {"PYTHONPYCACHEPREFIX": str(prefix)}


@dataclass(frozen=True)
class ScriptStart:
    """How one script file is started for one input."""

    command: list[str]
    stdin: str
    env: dict[str, str]


def read_input(input_data: str) -> tuple[str, bool]:
    """The text a script is sent for ``input_data``, and whether it is a later
    agent's input. A later agent's input goes as it is; other JSON is parsed
    and written again."""
    try:
        parsed = json.loads(input_data)
    except (json.JSONDecodeError, TypeError):
        return input_data, False
    if isinstance(parsed, dict) and "agent_name" in parsed and "input_data" in parsed:
        return input_data, True
    return json.dumps(parsed), False


class ScriptEnvironmentManager:
    """Manages environment variable preparation for script execution."""

    def __init__(
        self, base_environment: dict[str, str], agent_parameters: dict[str, Any]
    ):
        """Initialize with base environment and agent parameters.

        Args:
            base_environment: Base environment variables
            agent_parameters: Agent-specific parameters
        """
        self.base_environment = base_environment
        self.agent_parameters = agent_parameters

    def prepare_environment(
        self, input_data: str, direct_json: bool = False
    ) -> dict[str, str]:
        """Prepare environment with proper JSON handling.

        Args:
            input_data: Input data (raw or JSON)
            direct_json: If True, pass input_data directly as ScriptAgentInput JSON

        Returns:
            Environment dictionary with INPUT_DATA and AGENT_PARAMETERS
        """
        env = os.environ.copy()
        env.update(self.base_environment)

        if direct_json:
            # Full ScriptAgentInput JSON for schema-aware scripts
            env["INPUT_DATA"] = input_data
            # Raw input text with real newlines for text-processing
            # scripts (avoids JSON escape sequences like \n appearing
            # as literal characters).
            try:
                parsed = json.loads(input_data)
                env["INPUT_TEXT"] = parsed.get("input_data", "")
            except (json.JSONDecodeError, TypeError):
                env["INPUT_TEXT"] = input_data
            env["AGENT_PARAMETERS"] = json.dumps(self.agent_parameters)
        else:
            # Parse json_input to extract ScriptAgentInput for environment variables
            try:
                parsed_input = json.loads(input_data)
                # Extract the actual input data which should be ScriptAgentInput JSON
                actual_input = parsed_input.get("input", "")
                # Set INPUT_DATA environment variable for script compatibility
                if isinstance(actual_input, str):
                    env["INPUT_DATA"] = actual_input
                    env["INPUT_TEXT"] = actual_input
                else:
                    env["INPUT_DATA"] = json.dumps(actual_input)
                    env["INPUT_TEXT"] = json.dumps(actual_input)
                # Set AGENT_PARAMETERS for additional parameters
                env["AGENT_PARAMETERS"] = json.dumps(parsed_input.get("parameters", {}))
            except (json.JSONDecodeError, KeyError):
                # Fallback to passing raw input_data as INPUT_DATA
                env["INPUT_DATA"] = input_data
                env["INPUT_TEXT"] = input_data
                env["AGENT_PARAMETERS"] = "{}"

        return env


class ScriptAgent:
    """Agent that executes scripts/commands as part of an ensemble.

    Supports JSON I/O, script resolution, and Pydantic schema validation.
    """

    def __init__(
        self,
        name: str,
        config: dict[str, Any],
        project_dir: Path | None = None,
        run_dir: Path | None = None,
    ):
        """Initialize script agent with configuration.

        Args:
            name: Agent name
            config: Agent configuration including script and parameters
            project_dir: Optional project directory for script resolution
            run_dir: Optional run layer directory (one-run injection)
        """
        self.name = name
        self.config = config
        self.script = config.get("script", "")
        self.command = config.get("command", "")
        # The floor, for an agent constructed directly rather than through
        # ScriptAgentRunner (which fills in the ensemble's resolved bound).
        # A plain `.get(key, 60)` does NOT provide it: the key is usually
        # PRESENT and None, which is what left the subprocess unbounded
        # (#157). Not `or 60` either — that would swallow an explicit 0 and
        # silently disagree with the outer bound.
        configured_timeout = config.get("timeout_seconds")
        self.timeout = 60 if configured_timeout is None else configured_timeout
        self.environment = {
            **_bytecode_environment(project_dir, run_dir),
            **config.get("environment", {}),
        }

        if not self.script and not self.command:
            raise ValueError(
                f"Script agent {name} must have either 'script' or 'command'"
            )

        self._script_resolver = ScriptResolver(project_dir=project_dir, run_dir=run_dir)
        self.parameters = config.get("parameters", {})
        self._env_manager = ScriptEnvironmentManager(self.environment, self.parameters)

    def _resolve_and_classify(self, script_ref: str) -> tuple[str, bool]:
        """Resolve ``script_ref`` and classify it file-vs-inline, in one
        place, so the sites below consume the answer instead of each
        independently re-deriving it (#177).

        Delegates to ``ScriptResolver.resolve_and_classify``, which takes
        ONE observation of the filesystem for both halves. Calling the
        resolve and a separate classification predicate independently
        here — the shape round 1 review found live — let a bare name's
        file vanish in the gap BETWEEN those two calls: the resolve had
        already returned the bare name (found) while the later,
        independent classification saw it gone and called it inline, so
        the reference was handed to ``bash -c``, which runs whatever
        program shares that name on ``PATH``.

        One observation alone is not the whole fix (round 2 review): a
        bare name returned VERBATIM is still slashless, and handing a
        slashless name to the FILE branch's own interpreter is subject to
        the SAME PATH search if the file is gone by execution time —
        measured true, a same-named PATH impostor ran and reported
        success. ``resolve_and_classify`` anchors a bare file reference
        (``./name``) rather than returning it verbatim, so a name
        classified FILE here stays a path the shell CANNOT re-resolve via
        PATH: a vanished file fails loudly in either branch instead of
        silently falling back to inline execution or running an
        impostor.
        """
        return self._script_resolver.resolve_and_classify(script_ref)

    async def execute(
        self, input_data: str, context: dict[str, Any] | None = None
    ) -> str:
        """Execute the script with JSON I/O support.

        Args:
            input_data: Input data for the script
            context: Optional context variables

        Returns:
            JSON string output from script or error as JSON string
        """
        if context is None:
            context = {}

        try:
            if self.script:
                resolved_script, is_file = self._resolve_and_classify(self.script)
            else:
                resolved_script, is_file = None, False

            result = await self._run_script(
                resolved_script, is_file, self._json_input(input_data, context)
            )

            parsed_result = self._parse_output(result)
            if isinstance(parsed_result, dict):
                return json.dumps(parsed_result)
            return parsed_result

        except subprocess.TimeoutExpired:
            return json.dumps(
                {
                    "success": False,
                    "error": (f"Script timed out after {self.timeout} seconds"),
                }
            )
        except subprocess.CalledProcessError as e:
            return json.dumps(
                {
                    "success": False,
                    "error": (f"Script failed with exit code {e.returncode}"),
                    "stderr": e.stderr if e.stderr else "",
                }
            )
        except Exception as e:
            return json.dumps({"success": False, "error": str(e)})

    def _json_input(self, input_data: str, context: dict[str, Any]) -> str:
        """What a script reads on stdin, unless it is sent a later agent's
        input."""
        return json.dumps(
            {
                "input": input_data,
                "parameters": self.parameters,
                "context": context,
            }
        )

    def start_file(self, script_path: str, input_data: str) -> ScriptStart:
        """How the file at ``script_path`` is started on what a run hands a
        script agent. Raises for input a run refuses."""
        text, agent_input = read_input(input_data)
        if agent_input:
            ScriptAgentInput.model_validate_json(text)
            return self._agent_input_start(script_path, text)
        return self._wrapped_start(script_path, self._json_input(text, {}))

    def _wrapped_start(self, script_path: str, json_input: str) -> ScriptStart:
        return ScriptStart(
            command=self._get_interpreter(script_path) + [script_path],
            stdin=json_input,
            env=self._prepare_script_environment(json_input),
        )

    def _agent_input_start(self, script_path: str, input_json: str) -> ScriptStart:
        return ScriptStart(
            command=self._get_interpreter(script_path) + [script_path],
            stdin=input_json,
            env=self._env_manager.prepare_environment(input_json, direct_json=True),
        )

    async def run_file(self, start: ScriptStart) -> subprocess.CompletedProcess[str]:
        """Run a started script file under this agent's time limit. Raises
        ``CalledProcessError`` or ``TimeoutExpired``."""
        return await _run_subprocess(  # nosec B603
            start.command,
            input=start.stdin,
            capture_output=True,
            text=True,
            timeout=self.timeout,
            env=start.env,
            check=True,
        )

    async def _run_script(
        self, resolved_script: str | None, is_file: bool, json_input_str: str
    ) -> str:
        """Run the resolved script and return its output."""
        if resolved_script and is_file:
            return await self._execute_script_file(resolved_script, json_input_str)
        if resolved_script:
            return await self._execute_inline_script(resolved_script, json_input_str)
        return await self._execute_command_with_json(self.command, json_input_str)

    async def execute_with_schema(
        self, input_schema: ScriptAgentInput
    ) -> ScriptAgentOutput:
        """Execute script with Pydantic schema validation (ADR-001).

        Args:
            input_schema: Validated input schema

        Returns:
            Validated output schema

        Raises:
            ValueError: If schema validation fails
        """
        try:
            # Execute script with schema data
            raw_result = await self.execute(
                input_schema.input_data,
                {
                    "dependencies": input_schema.dependencies,
                    **input_schema.context,
                },
            )

            # Parse the raw JSON result
            result_dict = json.loads(raw_result)

            # Validate and return as ScriptAgentOutput schema
            return ScriptAgentOutput(**result_dict)

        except json.JSONDecodeError as e:
            # Handle non-JSON output
            return ScriptAgentOutput(
                success=False,
                error=f"Script output is not valid JSON: {str(e)}",
                data=raw_result if "raw_result" in locals() else None,
            )
        except Exception as e:
            # Handle execution errors with proper exception chaining (ADR-003)
            error_msg = f"Schema-based execution failed for {input_schema.agent_name}"
            return ScriptAgentOutput(success=False, error=f"{error_msg}: {str(e)}")

    async def execute_with_schema_json(self, input_json: str) -> str:
        """Execute script with ScriptAgentInput JSON directly (ADR-001).

        This method bypasses the double-wrapping issue by passing
        ScriptAgentInput JSON directly to the script via environment
        variables, maintaining JSON contract validation between
        ScriptResolver and EnsembleExecutor.

        Args:
            input_json: ScriptAgentInput JSON string

        Returns:
            JSON string output from script
        """
        try:
            # Validate the input is proper ScriptAgentInput
            input_schema = ScriptAgentInput.model_validate_json(input_json)

            # Resolve script path using ScriptResolver
            if self.script:
                resolved_script, is_file = self._resolve_and_classify(self.script)
            else:
                resolved_script, is_file = None, False

            # Execute the script with ScriptAgentInput JSON directly
            if resolved_script and is_file:
                result = await self._execute_script_file_with_schema_json(
                    resolved_script, input_json
                )
            elif resolved_script:
                # Inline script - execute with ScriptAgentInput JSON via stdin
                result = await self._execute_inline_script_with_schema_json(
                    resolved_script, input_json
                )
            else:
                # No script defined - fallback to regular execution
                schema_result = await self.execute_with_schema(input_schema)
                return json.dumps(schema_result.model_dump())

            return result

        except Exception as e:
            # Return error in ScriptAgentOutput format
            error_output = ScriptAgentOutput(
                success=False,
                error=f"Schema JSON execution failed: {str(e)}",
                data=None,
            )
            return json.dumps(error_output.model_dump())

    async def execute_with_user_input(
        self,
        input_data: str,
        context: dict[str, Any] | None = None,
        user_input_handler: Callable[[str], str] | None = None,
    ) -> str:
        """Execute the script with support for user input during execution.

        Args:
            input_data: Input data for the script
            context: Optional context variables
            user_input_handler: Optional handler for user input requests

        Returns:
            JSON string output from script or error as JSON string
        """
        if context is None:
            context = {}

        try:
            # Simple approach - try interactive execution if handler provided
            if user_input_handler:
                return await self._execute_interactive(
                    input_data, context, user_input_handler
                )
            else:
                # Fall back to normal execution
                return await self.execute(input_data, context)

        except Exception as e:
            return json.dumps({"success": False, "error": str(e)})

    async def _execute_interactive(
        self,
        input_data: str,
        context: dict[str, Any],
        user_input_handler: Callable[[str], str],
    ) -> str:
        """Execute script with interactive user input support.

        Args:
            input_data: Input data for the script
            context: Context variables
            user_input_handler: Handler for user input requests

        Returns:
            Final script output as JSON string
        """
        # Resolve script path
        if self.script:
            resolved_script, is_file = self._resolve_and_classify(self.script)
        else:
            resolved_script, is_file = None, False

        # Prepare JSON input
        json_input = {
            "input": input_data,
            "parameters": self.parameters,
            "context": context,
        }
        json_input_str = json.dumps(json_input)

        # For the minimal implementation, use subprocess with interactive I/O
        if resolved_script and is_file:
            return await self._execute_script_interactive(
                resolved_script, json_input_str, user_input_handler
            )
        else:
            # Fall back to normal execution for non-file scripts
            return await self.execute(input_data, context)

    async def _execute_script_interactive(
        self,
        script_path: str,
        json_input: str,
        user_input_handler: Callable[[str], str],
    ) -> str:
        """Execute script file with interactive user input support.

        Args:
            script_path: Path to script file
            json_input: JSON input to pass initially
            user_input_handler: Handler for user input requests

        Returns:
            Final script output
        """
        # Determine interpreter and prepare environment
        interpreter = self._get_interpreter(script_path)
        env = os.environ.copy()
        env.update(self.environment)

        # Start the process with stdin/stdout pipes
        process = subprocess.Popen(  # nosec B603
            interpreter + [script_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )

        try:
            return await self._handle_interactive_process(
                process, json_input, user_input_handler
            )
        except subprocess.TimeoutExpired:
            process.kill()
            return json.dumps(
                {
                    "success": False,
                    "error": (f"Script timed out after {self.timeout} seconds"),
                }
            )
        except Exception as e:
            process.kill()
            return json.dumps({"success": False, "error": str(e)})
        finally:
            self._cleanup_process(process)

    async def _handle_interactive_process(
        self,
        process: subprocess.Popen[str],
        json_input: str,
        user_input_handler: Callable[[str], str],
    ) -> str:
        """Handle the interactive process communication.

        Args:
            process: The subprocess
            json_input: Initial JSON input
            user_input_handler: Handler for user input requests

        Returns:
            Final script output as JSON string
        """
        # Send initial JSON input
        if process.stdin:
            process.stdin.write(json_input + "\n")
            process.stdin.flush()

        # Read and process output lines
        output_lines = self._read_and_process_output(process, user_input_handler)

        # Wait for process to complete
        process.wait(timeout=self.timeout)

        # Return final result
        return self._format_final_result(output_lines)

    def _read_and_process_output(
        self,
        process: subprocess.Popen[str],
        user_input_handler: Callable[[str], str],
    ) -> list[str]:
        """Read output lines and handle user input requests.

        Args:
            process: The subprocess
            user_input_handler: Handler for user input requests

        Returns:
            List of output lines
        """
        output_lines: list[str] = []
        if not process.stdout:
            return output_lines

        while True:
            line = process.stdout.readline()
            if not line:
                break

            output_lines.append(line.strip())

            # Check if this line is a user input request
            if self._handle_user_input_request(line, process, user_input_handler):
                continue

        return output_lines

    def _handle_user_input_request(
        self,
        line: str,
        process: subprocess.Popen[str],
        user_input_handler: Callable[[str], str],
    ) -> bool:
        """Handle a user input request if the line contains one.

        Args:
            line: Output line to check
            process: The subprocess
            user_input_handler: Handler for user input requests

        Returns:
            True if a user input request was handled, False otherwise
        """
        try:
            parsed_line = json.loads(line.strip())
            if (
                isinstance(parsed_line, dict)
                and parsed_line.get("type") == "user_input_request"
            ):
                prompt = parsed_line.get("prompt", "")
                user_response = user_input_handler(prompt)
                if process.stdin:
                    process.stdin.write(user_response + "\n")
                    process.stdin.flush()
                return True
        except json.JSONDecodeError:
            pass
        return False

    def _format_final_result(self, output_lines: list[str]) -> str:
        """Format the final result from output lines.

        Args:
            output_lines: List of output lines

        Returns:
            Final result as JSON string
        """
        if not output_lines:
            return json.dumps({"success": True, "output": ""})

        # Try to return the last JSON line that's not a user input request
        for line in reversed(output_lines):
            try:
                parsed = json.loads(line)
                if (
                    isinstance(parsed, dict)
                    and parsed.get("type") != "user_input_request"
                ):
                    return json.dumps(parsed)
            except json.JSONDecodeError:
                continue

        # If no JSON found, return the full output
        return json.dumps({"output": "\n".join(output_lines)})

    def _cleanup_process(self, process: subprocess.Popen[str]) -> None:
        """Clean up process resources.

        Args:
            process: The subprocess to clean up
        """
        if process.stdin:
            process.stdin.close()
        if process.stdout:
            process.stdout.close()
        if process.stderr:
            process.stderr.close()

    def _prepare_script_environment(self, json_input: str) -> dict[str, str]:
        """Prepare environment variables for script execution.

        Args:
            json_input: JSON input to parse for environment variables

        Returns:
            Environment dictionary with INPUT_DATA and AGENT_PARAMETERS
        """
        return self._env_manager.prepare_environment(json_input, direct_json=False)

    async def _execute_script_file(self, script_path: str, json_input: str) -> str:
        """Execute a script file with JSON input via stdin."""
        result = await self.run_file(self._wrapped_start(script_path, json_input))
        return result.stdout

    async def _execute_inline_script(self, script_content: str, json_input: str) -> str:
        """Execute inline script content with JSON input.

        Args:
            script_content: Script content to execute
            json_input: JSON input to pass via stdin

        Returns:
            Script output (stdout)
        """
        # Create temporary script file
        with tempfile.NamedTemporaryFile(mode="w", suffix=".sh", delete=False) as f:
            f.write("#!/bin/bash\n")
            f.write("set -euo pipefail\n")
            f.write(script_content)
            script_path = f.name

        try:
            os.chmod(script_path, 0o700)  # Only owner can read/write/execute

            # Execute with JSON input via stdin
            env = os.environ.copy()
            env.update(self.environment)

            # Parse json_input to extract ScriptAgentInput for env variables
            try:
                input_data = json.loads(json_input)
                # Extract the actual input data
                actual_input = input_data.get("input", "")
                # Set INPUT_DATA environment variable for script compat
                if isinstance(actual_input, str):
                    env["INPUT_DATA"] = actual_input
                else:
                    env["INPUT_DATA"] = json.dumps(actual_input)
                # Set AGENT_PARAMETERS for additional parameters
                env["AGENT_PARAMETERS"] = json.dumps(input_data.get("parameters", {}))
            except (json.JSONDecodeError, KeyError):
                # Fallback to passing raw json_input as INPUT_DATA
                env["INPUT_DATA"] = json_input
                env["AGENT_PARAMETERS"] = "{}"

            result = await _run_subprocess(  # nosec B603
                ["/bin/bash", script_path],
                input=json_input,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=env,
                check=True,
            )

            return result.stdout

        finally:
            Path(script_path).unlink(missing_ok=True)

    async def _execute_command_with_json(self, command: str, json_input: str) -> str:
        """Execute a command with JSON input via stdin.

        Args:
            command: Command to execute
            json_input: JSON input to pass via stdin

        Returns:
            Command output (stdout)
        """
        # Parse command safely
        args = shlex.split(command)
        if not args:
            raise RuntimeError("Empty command provided")

        # Validate executable safety
        self._validate_executable_safety(args[0])

        # Execute with JSON input via stdin
        env = os.environ.copy()
        env.update(self.environment)

        result = await _run_subprocess(  # nosec B603
            args,
            input=json_input,
            capture_output=True,
            text=True,
            timeout=self.timeout,
            env=env,
            check=True,
        )

        return result.stdout

    async def _execute_script_file_with_schema_json(
        self, script_path: str, input_json: str
    ) -> str:
        """Execute a script file with ScriptAgentInput JSON as it is."""
        result = await self.run_file(self._agent_input_start(script_path, input_json))
        return result.stdout.strip()

    async def _execute_inline_script_with_schema_json(
        self, script_content: str, input_json: str
    ) -> str:
        """Execute inline script with ScriptAgentInput JSON via stdin.

        Args:
            script_content: Inline script command to execute
            input_json: ScriptAgentInput JSON string

        Returns:
            Script output (stdout)
        """
        # Execute inline script with JSON input via stdin
        result = await _run_subprocess(  # nosec B602
            script_content,
            shell=True,
            capture_output=True,
            text=True,
            timeout=self.timeout,
            input=input_json,
            check=True,
        )

        return result.stdout.strip()

    def _validate_executable_safety(self, executable: str) -> None:
        """Validate that the executable is safe to run."""
        # Block obvious dangerous commands
        dangerous_commands = {
            "rm",
            "rmdir",
            "del",
            "format",
            "fdisk",
            "mkfs",
            "dd",
            "sudo",
            "su",
            "chmod",
            "chown",
            "passwd",
            "useradd",
            "userdel",
        }

        # Extract just the command name (handle paths)
        cmd_name = Path(executable).name

        if cmd_name in dangerous_commands:
            raise RuntimeError(
                f"Blocked dangerous command: {cmd_name}. "
                f"Script agents cannot execute system modification "
                f"commands."
            )

    def get_agent_type(self) -> str:
        """Return the agent type."""
        return "script"

    def _get_interpreter(self, script_path: str) -> list[str]:
        """Get the appropriate interpreter for a script file.

        Args:
            script_path: Path to the script file

        Returns:
            List of interpreter command parts
        """
        ext = Path(script_path).suffix.lower()

        # A .py script runs under the interpreter running llm-orc, not
        # whichever python3 the caller's PATH exposes (#154). Serving
        # scripts import llm_orc and its dependencies; resolving through
        # PATH let some of them die while stdlib-only scripts in the same
        # ensemble kept running, which is how a misconfigured serve
        # produced a half-dead pipeline instead of a clean failure (#152).
        # Same interpreter plus the inherited environment means an import
        # that works in-process works in the subprocess.
        #
        # Falls back when sys.executable cannot be re-invoked as a python:
        # empty (embedded), or a frozen bundle, where it points at the
        # llm-orc CLI itself and would take the script path as argv[1].
        host_python = (
            [sys.executable]
            if sys.executable and not getattr(sys, "frozen", False)
            else ["python3"]
        )

        interpreters = {
            ".py": host_python,
            ".python": host_python,
            ".sh": ["bash"],
            ".bash": ["bash"],
            ".js": ["node"],
            ".javascript": ["node"],
            ".rb": ["ruby"],
            ".ruby": ["ruby"],
        }

        return interpreters.get(ext, ["bash"])

    def _parse_output(self, output: str) -> dict[str, Any] | str:
        """Parse script output as JSON if possible.

        Args:
            output: Raw script output

        Returns:
            Parsed JSON dict or dict with raw output
        """
        output = output.strip()

        if not output:
            return {"success": True, "output": ""}

        try:
            # Try to parse as JSON
            parsed: dict[str, Any] = json.loads(output)
            return parsed
        except json.JSONDecodeError:
            # Return as structured output with raw text
            return {"success": True, "output": output}
