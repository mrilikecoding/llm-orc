"""The model profile settings offered to callers. A profile file may hold
others."""

from pydantic import BaseModel, Field

PROVIDER_DESCRIPTION = "Provider name (llama-server, anthropic-api, etc.)"
MODEL_DESCRIPTION = "Model identifier"


class ProfileSettings(BaseModel):
    """A field declared here is offered on create and update and written to
    the profile's file. A new field must be optional, with a plain default (no
    factory) that its own rules accept."""

    provider: str | None = Field(None, description=PROVIDER_DESCRIPTION)
    model: str | None = Field(None, description=MODEL_DESCRIPTION)
    system_prompt: str | None = Field(None, description="Optional system prompt")
    timeout_seconds: int | None = Field(None, description="Optional timeout")
    temperature: float | None = Field(
        None, description="Optional temperature (0.0-1.0)"
    )
    max_tokens: int | None = Field(
        None, description="Optional max tokens for generation"
    )


# Create treats "" and 0 as unset for these, and leaves them out of the file.
OMITTED_WHEN_EMPTY = frozenset({"system_prompt", "timeout_seconds"})
