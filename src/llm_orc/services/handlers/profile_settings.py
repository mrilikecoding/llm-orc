"""The settings a model profile can hold."""

from pydantic import BaseModel, Field


class ProfileSettings(BaseModel):
    """A field declared here is offered on create and update and written to
    the profile's file."""

    provider: str | None = None
    model: str | None = None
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
