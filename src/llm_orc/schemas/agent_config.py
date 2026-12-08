"""Pydantic agent config models (ADR-012).

Discriminated union for agent configurations: LLM, Script, and
(future) Ensemble agent types. Replaces dict[str, Any] agent configs
with validated, typed models.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BaseAgentConfig(BaseModel):
    """Shared fields for all agent types."""

    model_config = ConfigDict(extra="forbid")

    name: str
    depends_on: list[str | dict[str, Any]] = Field(default_factory=list)
    fan_out: bool = False
    input_key: str | None = None

    # Input-scoping (isolation primitive): "dependencies" composes the node's
    # input from its dependency results only, omitting the ensemble base input.
    # Verifier seats use this so context threaded into a shape's base input
    # never reaches them. None (default) keeps the full composition.
    input_scope: Literal["dependencies"] | None = None

    # Guard predicate (control-flow primitive): the node is skipped at
    # execution time when this evaluates false against upstream results.
    # e.g. "${gate.ok}" or "${gate.ok} == false". None means always run.
    when: str | None = None

    # Dependency-cascade override (fail-closed-composition, the
    # on_dependency_failure decision): "skip" (default) is today's rule
    # 1 cascade — the node never runs when none of its dependencies
    # succeeded. "run" lets a failure-handling node (a refusal composer,
    # a turn-tracing input) execute anyway, so it can read the failed
    # dependency's status/error and compose an honest response instead
    # of vanishing along with the failure it exists to report. The node
    # is still subject to `when:` (evaluated after) and to normal status
    # rules for its OWN result.
    on_dependency_failure: Literal["run", "skip"] = "skip"

    timeout_seconds: int | None = None

    # Fan-out instance metadata (runtime only, set by FanOutExpander)
    fan_out_chunk: Any | None = Field(default=None, exclude=True)
    fan_out_index: int | None = Field(default=None, exclude=True)
    fan_out_total: int | None = Field(default=None, exclude=True)
    fan_out_original: str | None = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def validate_on_dependency_failure_needs_dependencies(self) -> "BaseAgentConfig":
        """Invariant 14 (load-time validation): "run" on a node with no
        depends_on is a validation error — there is nothing for it to
        run despite the failure of."""
        if self.on_dependency_failure == "run" and not self.depends_on:
            msg = (
                "on_dependency_failure: run requires depends_on — "
                "a node with no dependencies has nothing to fail"
            )
            raise ValueError(msg)
        return self


class LlmAgentConfig(BaseAgentConfig):
    """Config for an LLM agent — sends input to a language model."""

    model_profile: str | None = None
    model: str | None = None
    provider: str | None = None
    system_prompt: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    options: dict[str, Any] | None = None
    response_format: str | dict[str, Any] | None = None
    output_format: str | None = None
    fallback_model_profile: str | None = None

    @model_validator(mode="after")
    def validate_model_source(self) -> "LlmAgentConfig":
        """Enforce Invariants 2 and 3.

        - Invariant 2: model without provider is invalid.
        - Invariant 3: model_profile XOR (model + provider).
        """
        has_profile = self.model_profile is not None
        has_model = self.model is not None
        has_provider = self.provider is not None

        if has_profile and has_model:
            msg = (
                "model_profile and model are mutually exclusive — "
                "use one or the other, not both"
            )
            raise ValueError(msg)

        if has_model and not has_provider:
            msg = "provider is required when model is specified"
            raise ValueError(msg)

        if has_provider and not has_model:
            msg = "model is required when provider is specified"
            raise ValueError(msg)

        if not has_profile and not has_model:
            msg = "LLM agent requires either model_profile or model + provider"
            raise ValueError(msg)

        return self


class ScriptAgentConfig(BaseAgentConfig):
    """Config for a script agent — executes a script subprocess."""

    script: str
    parameters: dict[str, Any] = Field(default_factory=dict)


class EnsembleAgentConfig(BaseAgentConfig):
    """Config for an ensemble agent — recursively executes another ensemble."""

    ensemble: str  # Static ensemble reference, resolved at load time


class LoopSpec(BaseModel):
    """The body + termination policy of a loop node (control-flow primitive)."""

    model_config = ConfigDict(extra="forbid")

    body: str  # ensemble run once per iteration
    until: str  # predicate over the body output; stop when true
    max_iterations: int = Field(gt=0)  # mandatory hard bound; no unbounded loops
    carry: str | None = None  # body-output field fed to the next iteration


class LoopAgentConfig(BaseAgentConfig):
    """Config for a loop agent — re-runs a body ensemble under a bound."""

    loop: LoopSpec


class DynamicDispatchAgentConfig(BaseAgentConfig):
    """Config for a dynamic-dispatch agent — resolves and runs an ensemble
    chosen at runtime from an upstream stage's output.

    Unlike EnsembleAgentConfig's load-time `ensemble` reference, `dispatch` is
    a `${ref}` template resolved at execution time against upstream results to
    the target ensemble's name.
    """

    dispatch: str

    # Runtime-only: the target ensemble name resolved at the phase layer from
    # `dispatch` against results_dict (set by DispatchResolver, read by the
    # runner). Excluded from serialization, like the fan-out runtime fields.
    dispatch_resolved: str | None = Field(default=None, exclude=True)


class ClientEffectAgentConfig(BaseAgentConfig):
    """Config for a client-effect agent: ask the client of the serve to do
    something and suspend until it has answered.

    ``client: run`` asks for a command from the closed registry. ``command``
    names a registry entry, literally or as a ``${dep.field}`` template;
    ``args`` is the command's parameters, a literal mapping or a
    ``${dep.field}`` template. A model never supplies command text.

    ``client: write`` asks for one file in the scratch root. ``path`` and
    ``content`` are each a literal or one ``${dep.field}`` template.

    Templates are resolved at the phase layer like a dispatch target.
    """

    client: Literal["run", "write"]  # read and glob come later
    command: str | None = None
    args: dict[str, Any] | str = Field(default_factory=dict)
    path: str | None = None
    content: str | None = None

    # Runtime-only: the templates above resolved at the phase layer from
    # accumulated results (set by DispatchResolver, read by the runner).
    command_resolved: Any = Field(default=None, exclude=True)
    args_resolved: Any = Field(default=None, exclude=True)
    path_resolved: Any = Field(default=None, exclude=True)
    content_resolved: Any = Field(default=None, exclude=True)

    def templates(self) -> list[str]:
        """The fields that may hold a ``${dep.field}`` reference, as text."""
        fields = (self.command, self.args, self.path, self.content)
        return [field for field in fields if isinstance(field, str)]

    @model_validator(mode="after")
    def validate_fields_match_kind(self) -> "ClientEffectAgentConfig":
        """A run node needs a command and takes no write fields; a write node
        needs a path and content and takes no run fields."""
        name = f"Agent '{self.name}'"
        if self.client == "run":
            if self.command is None:
                raise ValueError(f"{name}: client run needs a command")
            if self.path is not None or self.content is not None:
                raise ValueError(f"{name}: client run takes no path or content")
        else:
            if self.path is None or self.content is None:
                raise ValueError(f"{name}: client write needs path and content")
            if self.command is not None or "args" in self.model_fields_set:
                raise ValueError(f"{name}: client write takes no command or args")
        return self


AgentConfig = (
    LlmAgentConfig
    | ScriptAgentConfig
    | EnsembleAgentConfig
    | LoopAgentConfig
    | DynamicDispatchAgentConfig
    | ClientEffectAgentConfig
)


def parse_agent_config(data: dict[str, Any]) -> AgentConfig:
    """Parse a raw dict into the correct AgentConfig subtype.

    Discriminates by key presence:
    - 'script' -> ScriptAgentConfig
    - 'loop' -> LoopAgentConfig
    - 'dispatch' -> DynamicDispatchAgentConfig
    - 'client' -> ClientEffectAgentConfig
    - 'ensemble' -> EnsembleAgentConfig
    - 'model_profile' or 'model' -> LlmAgentConfig
    """
    if "client" in data:
        return ClientEffectAgentConfig(**data)
    if "script" in data:
        return ScriptAgentConfig(**data)
    if "loop" in data:
        return LoopAgentConfig(**data)
    if "dispatch" in data:
        return DynamicDispatchAgentConfig(**data)
    if "ensemble" in data:
        return EnsembleAgentConfig(**data)
    if "model_profile" in data or "model" in data:
        return LlmAgentConfig(**data)
    # Try LlmAgentConfig to get a useful validation error
    return LlmAgentConfig(**data)
