"""Tests for OpenAI-compatible model implementation."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from llm_orc.models.base import HTTPConnectionPool
from llm_orc.models.openai_compat import OpenAICompatibleModel


class TestOpenAICompatibleModelInit:
    """Test OpenAICompatibleModel initialization."""

    def test_defaults(self) -> None:
        """Should initialize with sensible defaults."""
        model = OpenAICompatibleModel(model_name="gpt-4o")

        assert model.model_name == "gpt-4o"
        assert model.base_url == "https://api.openai.com/v1"
        assert model.api_key is None
        assert model.temperature is None
        assert model.max_tokens is None

    def test_custom_base_url(self) -> None:
        """Should accept a custom base_url."""
        model = OpenAICompatibleModel(
            model_name="deepseek-coder-v2",
            base_url="http://localhost:8000/v1",
        )

        assert model.base_url == "http://localhost:8000/v1"

    def test_with_api_key(self) -> None:
        """Should accept an API key."""
        model = OpenAICompatibleModel(
            model_name="gpt-4o",
            api_key="sk-test-key",
        )

        assert model.api_key == "sk-test-key"

    def test_accepts_temperature_and_max_tokens(self) -> None:
        """Should accept temperature and max_tokens kwargs."""
        model = OpenAICompatibleModel(
            model_name="gpt-4o",
            temperature=0.7,
            max_tokens=2000,
        )

        assert model.temperature == 0.7
        assert model.max_tokens == 2000

    def test_name_property(self) -> None:
        """Should return a descriptive name."""
        model = OpenAICompatibleModel(model_name="gpt-4o")
        assert model.name == "openai-compat-gpt-4o"


class TestOpenAICompatibleModelGenerate:
    """Test generate_response behavior."""

    @pytest.fixture
    def model(self) -> OpenAICompatibleModel:
        """Create a model with API key for testing."""
        return OpenAICompatibleModel(
            model_name="gpt-4o",
            api_key="sk-test-key",
        )

    @pytest.fixture
    def model_no_key(self) -> OpenAICompatibleModel:
        """Create a model without API key (local endpoint)."""
        return OpenAICompatibleModel(
            model_name="deepseek-coder-v2",
            base_url="http://localhost:8000/v1",
        )

    @pytest.fixture
    def mock_success_response(self) -> MagicMock:
        """Create a mock successful HTTP response."""
        response = MagicMock()
        response.status_code = 200
        response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": "Hello from OpenAI!",
                    }
                }
            ],
            "usage": {
                "prompt_tokens": 15,
                "completion_tokens": 5,
                "total_tokens": 20,
            },
        }
        return response

    @pytest.mark.asyncio
    async def test_generates_response(
        self, model: OpenAICompatibleModel, mock_success_response: MagicMock
    ) -> None:
        """Should generate response and return content."""
        mock_client = AsyncMock()
        mock_client.post.return_value = mock_success_response

        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=mock_client,
        ):
            result = await model.generate_response(
                "Hello", role_prompt="You are helpful."
            )

        assert result == "Hello from OpenAI!"

    @pytest.mark.asyncio
    async def test_request_url(
        self, model: OpenAICompatibleModel, mock_success_response: MagicMock
    ) -> None:
        """Should POST to {base_url}/chat/completions."""
        mock_client = AsyncMock()
        mock_client.post.return_value = mock_success_response

        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=mock_client,
        ):
            await model.generate_response("Hello", role_prompt="You are helpful.")

        call_args = mock_client.post.call_args
        assert call_args[0][0] == "https://api.openai.com/v1/chat/completions"

    @pytest.mark.asyncio
    async def test_request_url_custom_base(
        self, model_no_key: OpenAICompatibleModel, mock_success_response: MagicMock
    ) -> None:
        """Should use custom base_url for the endpoint."""
        mock_client = AsyncMock()
        mock_client.post.return_value = mock_success_response

        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=mock_client,
        ):
            await model_no_key.generate_response(
                "Hello", role_prompt="You are helpful."
            )

        call_args = mock_client.post.call_args
        assert call_args[0][0] == "http://localhost:8000/v1/chat/completions"

    @pytest.mark.asyncio
    async def test_authorization_header_with_key(
        self, model: OpenAICompatibleModel, mock_success_response: MagicMock
    ) -> None:
        """Should include Authorization header when API key is provided."""
        mock_client = AsyncMock()
        mock_client.post.return_value = mock_success_response

        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=mock_client,
        ):
            await model.generate_response("Hello", role_prompt="You are helpful.")

        call_kwargs = mock_client.post.call_args[1]
        assert call_kwargs["headers"]["Authorization"] == "Bearer sk-test-key"

    @pytest.mark.asyncio
    async def test_no_authorization_header_without_key(
        self, model_no_key: OpenAICompatibleModel, mock_success_response: MagicMock
    ) -> None:
        """Should not include Authorization header when no API key."""
        mock_client = AsyncMock()
        mock_client.post.return_value = mock_success_response

        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=mock_client,
        ):
            await model_no_key.generate_response(
                "Hello", role_prompt="You are helpful."
            )

        call_kwargs = mock_client.post.call_args[1]
        assert "Authorization" not in call_kwargs["headers"]

    @pytest.mark.asyncio
    async def test_request_body_structure(
        self, model: OpenAICompatibleModel, mock_success_response: MagicMock
    ) -> None:
        """Should send correct request body with model and messages."""
        mock_client = AsyncMock()
        mock_client.post.return_value = mock_success_response

        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=mock_client,
        ):
            await model.generate_response("Hello", role_prompt="You are helpful.")

        call_kwargs = mock_client.post.call_args[1]
        body = call_kwargs["json"]
        assert body["model"] == "gpt-4o"
        assert body["messages"] == [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]

    @pytest.mark.asyncio
    async def test_temperature_and_max_tokens_pass_through(
        self, mock_success_response: MagicMock
    ) -> None:
        """Should include temperature and max_tokens in request body."""
        model = OpenAICompatibleModel(
            model_name="gpt-4o",
            api_key="sk-test",
            temperature=0.3,
            max_tokens=500,
        )
        mock_client = AsyncMock()
        mock_client.post.return_value = mock_success_response

        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=mock_client,
        ):
            await model.generate_response("Hi", role_prompt="Be helpful.")

        call_kwargs = mock_client.post.call_args[1]
        body = call_kwargs["json"]
        assert body["temperature"] == 0.3
        assert body["max_tokens"] == 500

    @pytest.mark.asyncio
    async def test_omits_temperature_and_max_tokens_when_none(
        self, model: OpenAICompatibleModel, mock_success_response: MagicMock
    ) -> None:
        """Should not include temperature/max_tokens when not set."""
        mock_client = AsyncMock()
        mock_client.post.return_value = mock_success_response

        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=mock_client,
        ):
            await model.generate_response("Hi", role_prompt="Be helpful.")

        call_kwargs = mock_client.post.call_args[1]
        body = call_kwargs["json"]
        assert "temperature" not in body
        assert "max_tokens" not in body

    @pytest.mark.asyncio
    async def test_records_real_token_usage(
        self, model: OpenAICompatibleModel, mock_success_response: MagicMock
    ) -> None:
        """Should record real token usage from response, not estimates."""
        mock_client = AsyncMock()
        mock_client.post.return_value = mock_success_response

        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=mock_client,
        ):
            await model.generate_response("Hello", role_prompt="You are helpful.")

        usage = model.get_last_usage()
        assert usage is not None
        assert usage["input_tokens"] == 15
        assert usage["output_tokens"] == 5
        assert usage["total_tokens"] == 20
        assert usage["cost_usd"] == 0.0
        assert usage["model"] == "gpt-4o"

    @pytest.mark.asyncio
    async def test_error_on_non_200_response(
        self, model: OpenAICompatibleModel
    ) -> None:
        """Should raise on non-200 HTTP status."""
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_response.text = "Internal Server Error"

        mock_client = AsyncMock()
        mock_client.post.return_value = mock_response

        with (
            patch(
                "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
                return_value=mock_client,
            ),
            pytest.raises(
                RuntimeError,
                match="OpenAI-compatible API error.*500",
            ),
        ):
            await model.generate_response("Hello", role_prompt="You are helpful.")


class TestOpenAICompatibleModelToolCalling:
    """Test generate_with_tools behavior.

    OpenAI-compat is the first provider to implement tool calling under
    the extended ModelInterface — covers Ollama, OpenAI, OpenRouter,
    LM Studio, etc. The request/response shape is OpenAI's standard
    tool-calling format.
    """

    @pytest.fixture
    def model(self) -> OpenAICompatibleModel:
        return OpenAICompatibleModel(model_name="gpt-4o", api_key="sk-test-key")

    def test_supports_tool_calling_is_true(self) -> None:
        assert OpenAICompatibleModel.supports_tool_calling is True

    def _tool_calling_response(
        self,
        *,
        content: str | None = "Hello!",
        tool_calls: list[dict[str, object]] | None = None,
        finish_reason: str = "stop",
        usage: dict[str, int] | None = None,
    ) -> MagicMock:
        mock = MagicMock()
        mock.status_code = 200
        message: dict[str, object] = {"content": content}
        if tool_calls is not None:
            message["tool_calls"] = tool_calls
        mock.json.return_value = {
            "choices": [{"message": message, "finish_reason": finish_reason}],
            "usage": usage
            or {"prompt_tokens": 15, "completion_tokens": 5, "total_tokens": 20},
        }
        return mock

    @pytest.mark.asyncio
    async def test_generate_with_tools_parses_content_only_response(
        self, model: OpenAICompatibleModel
    ) -> None:
        """LLM emits text only — no tool_calls, finish_reason stop."""
        mock_client = AsyncMock()
        mock_client.post.return_value = self._tool_calling_response(
            content="I don't need any tools."
        )

        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=mock_client,
        ):
            result = await model.generate_with_tools(
                messages=[{"role": "user", "content": "hi"}],
                tools=[{"type": "function", "function": {"name": "x"}}],
            )

        assert result.content == "I don't need any tools."
        assert result.tool_calls == []
        assert result.finish_reason == "stop"
        assert result.usage.prompt_tokens == 15
        assert result.usage.completion_tokens == 5
        assert result.usage.total_tokens == 20

    @pytest.mark.asyncio
    async def test_generate_with_tools_parses_tool_calls(
        self, model: OpenAICompatibleModel
    ) -> None:
        """LLM emits tool calls — content may be null, tool_calls populated."""
        mock_client = AsyncMock()
        mock_client.post.return_value = self._tool_calling_response(
            content=None,  # common when only tool calls emitted
            tool_calls=[
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {
                        "name": "list_ensembles",
                        "arguments": "{}",
                    },
                },
                {
                    "id": "call_456",
                    "type": "function",
                    "function": {
                        "name": "invoke_ensemble",
                        "arguments": '{"name":"analysis","input":"x"}',
                    },
                },
            ],
            finish_reason="tool_calls",
        )

        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=mock_client,
        ):
            result = await model.generate_with_tools(
                messages=[{"role": "user", "content": "check"}],
                tools=[{"type": "function", "function": {"name": "list_ensembles"}}],
            )

        assert result.content == ""  # null content normalized to empty string
        assert result.finish_reason == "tool_calls"
        assert len(result.tool_calls) == 2
        assert result.tool_calls[0].id == "call_123"
        assert result.tool_calls[0].name == "list_ensembles"
        assert result.tool_calls[0].arguments_json == "{}"
        assert result.tool_calls[1].id == "call_456"
        assert result.tool_calls[1].name == "invoke_ensemble"
        assert result.tool_calls[1].arguments_json == '{"name":"analysis","input":"x"}'

    @pytest.mark.asyncio
    async def test_generate_with_tools_sends_messages_and_tools_in_body(
        self, model: OpenAICompatibleModel
    ) -> None:
        mock_client = AsyncMock()
        mock_client.post.return_value = self._tool_calling_response()

        messages = [{"role": "user", "content": "hello"}]
        tools = [{"type": "function", "function": {"name": "test_tool"}}]

        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=mock_client,
        ):
            await model.generate_with_tools(messages=messages, tools=tools)

        call_args = mock_client.post.call_args
        assert call_args[0][0] == "https://api.openai.com/v1/chat/completions"
        body = call_args[1]["json"]
        assert body["model"] == "gpt-4o"
        assert body["messages"] == messages
        assert body["tools"] == tools
        # The tool-calling endpoint is non-streaming — streaming is a
        # Serving-Layer concern, the LLM adapter returns a single response.
        assert body.get("stream") is not True

    @pytest.mark.asyncio
    async def test_generate_with_tools_uses_bearer_token_when_provided(
        self, model: OpenAICompatibleModel
    ) -> None:
        mock_client = AsyncMock()
        mock_client.post.return_value = self._tool_calling_response()

        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=mock_client,
        ):
            await model.generate_with_tools(messages=[], tools=[])

        headers = mock_client.post.call_args[1]["headers"]
        assert headers["Authorization"] == "Bearer sk-test-key"

    @pytest.mark.asyncio
    async def test_generate_with_tools_omits_authorization_when_no_key(
        self,
    ) -> None:
        """Ollama and local endpoints typically accept no API key."""
        model = OpenAICompatibleModel(
            model_name="llama3.1", base_url="http://localhost:11434/v1"
        )
        mock_client = AsyncMock()
        mock_client.post.return_value = self._tool_calling_response()

        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=mock_client,
        ):
            await model.generate_with_tools(messages=[], tools=[])

        headers = mock_client.post.call_args[1]["headers"]
        assert "Authorization" not in headers

    @pytest.mark.asyncio
    async def test_generate_with_tools_raises_on_non_200(
        self, model: OpenAICompatibleModel
    ) -> None:
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_response.text = "server error"
        mock_client = AsyncMock()
        mock_client.post.return_value = mock_response

        with (
            patch(
                "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
                return_value=mock_client,
            ),
            pytest.raises(
                RuntimeError,
                match="OpenAI-compatible tool-calling API error.*500",
            ),
        ):
            await model.generate_with_tools(messages=[], tools=[])

    @pytest.mark.asyncio
    async def test_generate_with_tools_typed_error_when_model_lacks_tool_support(
        self, model: OpenAICompatibleModel
    ) -> None:
        """Ollama returns 400 with a clear "does not support tools" message
        when the configured model has no tool-calling capability metadata.

        Empirical finding (research log 2026-04-28, S0-CAP-8): with
        ``deepseek-r1:8b`` configured as the orchestrator profile,
        Ollama returned exactly this error on the first turn. The
        existing 500-style ``RuntimeError`` propagated as a generic
        500 to the SSE stream, leading OpenCode to retry silently.
        Distinguishing this configuration error from a transport
        failure with a typed ``ToolCallingNotSupportedError`` lets the
        operator surface (and downstream code) treat it as a setup
        error rather than retry against an impossible target.
        """
        from llm_orc.models.base import ToolCallingNotSupportedError

        mock_response = MagicMock()
        mock_response.status_code = 400
        mock_response.text = (
            '{"error":{"message":"registry.ollama.ai/library/deepseek-r1:8b'
            ' does not support tools","type":"invalid_request_error"}}'
        )
        mock_client = AsyncMock()
        mock_client.post.return_value = mock_response

        with (
            patch(
                "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
                return_value=mock_client,
            ),
            pytest.raises(
                ToolCallingNotSupportedError,
                match="does not support tools",
            ),
        ):
            await model.generate_with_tools(messages=[], tools=[])


class TestOpenAICompatibleModelOptions:
    """Scenario: provider options that ``OllamaModel`` carried (#90).

    ``think`` is a chat-template switch, not a sampling option: llama-server
    reads it as ``chat_template_kwargs.enable_thinking`` (spike 2026-09-16,
    issue #90: 1.2 s / 28 tokens with it off vs 76 s / 1500 with it on).
    """

    @pytest.fixture
    def mock_success_response(self) -> MagicMock:
        response = MagicMock()
        response.status_code = 200
        response.json.return_value = {
            "choices": [{"message": {"content": "x"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }
        return response

    @pytest.mark.asyncio
    async def test_think_lifted_from_options_to_chat_template_kwargs(
        self, mock_success_response: MagicMock
    ) -> None:
        model = OpenAICompatibleModel(
            model_name="qwen3-8b",
            base_url="http://localhost:8080/v1",
            options={"think": False},
        )
        mock_client = AsyncMock()
        mock_client.post.return_value = mock_success_response

        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=mock_client,
        ):
            await model.generate_response("hello", role_prompt="system prompt")

        body = mock_client.post.call_args[1]["json"]
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert "think" not in body

    @pytest.mark.asyncio
    async def test_no_chat_template_kwargs_when_think_not_configured(
        self, mock_success_response: MagicMock
    ) -> None:
        model = OpenAICompatibleModel(
            model_name="qwen3-8b",
            base_url="http://localhost:8080/v1",
            options={"seed": 11},
        )
        mock_client = AsyncMock()
        mock_client.post.return_value = mock_success_response

        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=mock_client,
        ):
            await model.generate_response("hello", role_prompt="system prompt")

        body = mock_client.post.call_args[1]["json"]
        assert "chat_template_kwargs" not in body

    @pytest.mark.asyncio
    async def test_remaining_options_pass_through_without_overriding_explicit(
        self, mock_success_response: MagicMock
    ) -> None:
        """Sampling options ride at the top level of the OpenAI-compat body
        (llama-server accepts ``seed``, ``top_p``, ``top_k``, ...); an explicit
        ``temperature`` keeps precedence over one smuggled in via options."""
        model = OpenAICompatibleModel(
            model_name="qwen3-8b",
            base_url="http://localhost:8080/v1",
            temperature=0.0,
            options={"seed": 11, "top_p": 0.9, "temperature": 0.7},
        )
        mock_client = AsyncMock()
        mock_client.post.return_value = mock_success_response

        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=mock_client,
        ):
            await model.generate_response("hello", role_prompt="system prompt")

        body = mock_client.post.call_args[1]["json"]
        assert body["seed"] == 11
        assert body["top_p"] == 0.9
        assert body["temperature"] == 0.0

    @pytest.mark.asyncio
    async def test_tool_calling_path_applies_the_same_options(
        self, mock_success_response: MagicMock
    ) -> None:
        mock_success_response.json.return_value = {
            "choices": [{"message": {"content": "x"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        model = OpenAICompatibleModel(
            model_name="qwen3-8b",
            base_url="http://localhost:8080/v1",
            options={"think": False, "seed": 11},
        )
        mock_client = AsyncMock()
        mock_client.post.return_value = mock_success_response

        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=mock_client,
        ):
            await model.generate_with_tools(
                messages=[{"role": "user", "content": "hi"}], tools=[]
            )

        body = mock_client.post.call_args[1]["json"]
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["seed"] == 11


class TestOpenAICompatibleModelResponseFormat:
    """Scenario: the ``format`` an agent config carries (a JSON schema dict, or
    the string ``json``) maps onto OpenAI's ``response_format`` (#90 spike:
    llama-server honors ``json_schema`` and returned schema-valid JSON)."""

    @pytest.fixture
    def mock_success_response(self) -> MagicMock:
        response = MagicMock()
        response.status_code = 200
        response.json.return_value = {
            "choices": [{"message": {"content": "{}"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }
        return response

    @pytest.mark.asyncio
    async def test_schema_dict_becomes_json_schema_response_format(
        self, mock_success_response: MagicMock
    ) -> None:
        schema = {"type": "object", "properties": {"verdict": {"type": "string"}}}
        model = OpenAICompatibleModel(
            model_name="qwen3-8b",
            base_url="http://localhost:8080/v1",
            response_format=schema,
        )
        mock_client = AsyncMock()
        mock_client.post.return_value = mock_success_response

        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=mock_client,
        ):
            await model.generate_response("hello", role_prompt="system prompt")

        body = mock_client.post.call_args[1]["json"]
        assert body["response_format"] == {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": schema},
        }

    @pytest.mark.asyncio
    async def test_json_string_becomes_json_object_response_format(
        self, mock_success_response: MagicMock
    ) -> None:
        model = OpenAICompatibleModel(
            model_name="qwen3-8b",
            base_url="http://localhost:8080/v1",
            response_format="json",
        )
        mock_client = AsyncMock()
        mock_client.post.return_value = mock_success_response

        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=mock_client,
        ):
            await model.generate_response("hello", role_prompt="system prompt")

        body = mock_client.post.call_args[1]["json"]
        assert body["response_format"] == {"type": "json_object"}


class TestOpenAICompatibleModelTimings:
    """Scenario: llama-server's ``timings`` block carries the raw counts the
    serve's truncation backstop reads (turn_trace, C2 #145 / #151) under the
    keys ``OllamaModel`` used. ``prompt_n + cache_n`` is the full prompt as
    processed (cache hits are still prompt tokens); ``predicted_n`` is the
    generation. Only present when the server actually returned them."""

    def _response(self, timings: dict[str, Any] | None) -> MagicMock:
        response = MagicMock()
        response.status_code = 200
        payload: dict[str, Any] = {
            "choices": [{"message": {"content": "x"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 45, "completion_tokens": 28},
        }
        if timings is not None:
            payload["timings"] = timings
        response.json.return_value = payload
        return response

    @pytest.mark.asyncio
    async def test_timings_recorded_as_raw_counts_and_durations(self) -> None:
        model = OpenAICompatibleModel(
            model_name="qwen3-8b", base_url="http://localhost:8080/v1"
        )
        mock_client = AsyncMock()
        mock_client.post.return_value = self._response(
            {
                "prompt_n": 3,
                "cache_n": 42,
                "predicted_n": 28,
                "prompt_ms": 12.5,
                "predicted_ms": 1100.0,
            }
        )

        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=mock_client,
        ):
            await model.generate_response("hello", role_prompt="system prompt")

        usage = model.get_last_usage()
        assert usage is not None
        assert usage["prompt_eval_count"] == 45
        assert usage["eval_count"] == 28
        assert usage["prompt_eval_duration_ns"] == 12_500_000
        assert usage["eval_duration_ns"] == 1_100_000_000

    @pytest.mark.asyncio
    async def test_no_raw_counts_when_server_sends_no_timings(self) -> None:
        model = OpenAICompatibleModel(
            model_name="gpt-4o", base_url="https://api.openai.com/v1"
        )
        mock_client = AsyncMock()
        mock_client.post.return_value = self._response(None)

        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=mock_client,
        ):
            await model.generate_response("hello", role_prompt="system prompt")

        usage = model.get_last_usage()
        assert usage is not None
        assert "prompt_eval_count" not in usage
        assert "eval_count" not in usage

    @pytest.mark.asyncio
    async def test_tool_calling_path_records_timings_too(self) -> None:
        model = OpenAICompatibleModel(
            model_name="qwen3-8b", base_url="http://localhost:8080/v1"
        )
        mock_client = AsyncMock()
        mock_client.post.return_value = self._response(
            {
                "prompt_n": 174,
                "cache_n": 0,
                "predicted_n": 30,
                "prompt_ms": 400.0,
                "predicted_ms": 900.0,
            }
        )

        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=mock_client,
        ):
            await model.generate_with_tools(
                messages=[{"role": "user", "content": "hi"}], tools=[]
            )

        usage = model.get_last_usage()
        assert usage is not None
        assert usage["prompt_eval_count"] == 174
        assert usage["eval_count"] == 30


def _mock_transport_client(
    captured: list[httpx.Request],
) -> httpx.AsyncClient:
    """A real httpx.AsyncClient over a MockTransport — the request that
    reaches ``handler`` is the one httpx actually built (headers merged,
    body serialized), not a mock's recorded call args (Doctrine 11: pin
    what reaches the wire)."""

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "x"}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            },
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


class TestOpenCodeGoSessionHeader:
    """Scenario: OpenCode Go asks every client for a stable
    ``x-opencode-session`` header per conversation, for routing and
    prompt-cache optimization (docs: opencode.ai/docs/go/; measured
    2026-09-22: a request without it 400s with ``MissingSessionID``).

    Detected by base_url (host ``opencode.ai``, path under ``/zen/go``),
    not by provider string, so it also catches a profile that points at
    the Go endpoint under any provider label. Go's pay-as-you-go sibling
    (``opencode.ai/zen/v1``, no ``/go``) is NOT in scope (#90 plan §C).
    """

    async def _post(self, model: OpenAICompatibleModel) -> httpx.Request:
        captured: list[httpx.Request] = []
        client = _mock_transport_client(captured)
        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=client,
        ):
            await model.generate_response("hello", role_prompt="system")
        return captured[0]

    async def test_go_endpoint_sends_session_header(self) -> None:
        model = OpenAICompatibleModel(
            model_name="minimax-m2.5",
            base_url="https://opencode.ai/zen/go/v1",
            execution_id="exec-123",
        )

        request = await self._post(model)

        assert request.headers["x-opencode-session"] == "exec-123"

    async def test_go_endpoint_at_the_inference_path_sends_session_header(
        self,
    ) -> None:
        """Go's API base moved to ``opencode.ai/inference/go`` (docs read
        2026-12-06; the old ``/zen/go/v1`` answers 401)."""
        model = OpenAICompatibleModel(
            model_name="qwen3.8-flash",
            base_url="https://opencode.ai/inference/go/v1",
            execution_id="exec-123",
        )

        request = await self._post(model)

        assert request.headers["x-opencode-session"] == "exec-123"

    async def test_non_go_endpoint_omits_session_header(self) -> None:
        model = OpenAICompatibleModel(
            model_name="qwen3-8b",
            base_url="http://localhost:8080/v1",
            execution_id="exec-123",
        )

        request = await self._post(model)

        assert "x-opencode-session" not in request.headers

    async def test_pay_as_you_go_zen_endpoint_omits_session_header(self) -> None:
        """``opencode.ai/zen/v1`` (no ``/go``) is not Go traffic."""
        model = OpenAICompatibleModel(
            model_name="minimax-m2.5",
            base_url="https://opencode.ai/zen/v1",
            execution_id="exec-123",
        )

        request = await self._post(model)

        assert "x-opencode-session" not in request.headers

    async def test_go_endpoint_without_execution_id_omits_session_header(
        self,
    ) -> None:
        model = OpenAICompatibleModel(
            model_name="minimax-m2.5",
            base_url="https://opencode.ai/zen/go/v1",
        )

        request = await self._post(model)

        assert "x-opencode-session" not in request.headers

    async def test_tool_calling_path_also_sends_session_header(self) -> None:
        model = OpenAICompatibleModel(
            model_name="minimax-m2.5",
            base_url="https://opencode.ai/zen/go/v1",
            execution_id="exec-123",
        )
        captured: list[httpx.Request] = []
        client = _mock_transport_client(captured)

        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=client,
        ):
            await model.generate_with_tools(
                messages=[{"role": "user", "content": "hi"}], tools=[]
            )

        assert captured[0].headers["x-opencode-session"] == "exec-123"

    async def test_two_agents_sharing_an_execution_send_the_same_id(self) -> None:
        """Doctrine 11: two agents in one execution send the SAME id —
        pinned here by constructing two model instances with the same
        execution_id, the shape ModelFactory produces for agents sharing
        one ModelFactory instance (see test_model_factory.py for the
        factory-level wiring pin)."""
        captured: list[httpx.Request] = []
        client = _mock_transport_client(captured)

        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=client,
        ):
            for _ in range(2):
                model = OpenAICompatibleModel(
                    model_name="minimax-m2.5",
                    base_url="https://opencode.ai/zen/go/v1",
                    execution_id="exec-shared",
                )
                await model.generate_response("hello", role_prompt="system")

        assert captured[0].headers["x-opencode-session"] == "exec-shared"
        assert captured[1].headers["x-opencode-session"] == "exec-shared"


class TestRequestBudget:
    """The agent's budget bounds the HTTP read.

    The shared client reads for 180 s by default; a non-streaming compile
    on a CPU seat took longer (remote host 2026-10-10: 23 tok/s prompt, a
    5k-token input) and died there while the agent's own 900 s bound sat
    unused, with ``str(ReadTimeout)`` == '' as the only record. Two
    answers to "how long may this run" (cf. #157); the request now carries
    the agent's, and a timeout says what it was.
    """

    def _ok(self) -> MagicMock:
        response = MagicMock()
        response.status_code = 200
        response.json.return_value = {
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }
        return response

    @pytest.mark.asyncio
    async def test_generate_response_reads_for_the_budget(self) -> None:
        model = OpenAICompatibleModel(
            model_name="qwen3-8b",
            base_url="http://127.0.0.1:8080/v1",
            timeout_seconds=900,
        )
        mock_client = AsyncMock()
        mock_client.post.return_value = self._ok()
        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=mock_client,
        ):
            await model.generate_response("compile", role_prompt="x")
        timeout = mock_client.post.call_args.kwargs["timeout"]
        assert isinstance(timeout, httpx.Timeout)
        assert timeout.read == 900

    @pytest.mark.asyncio
    async def test_generate_with_tools_reads_for_the_budget(self) -> None:
        model = OpenAICompatibleModel(
            model_name="qwen3-8b",
            base_url="http://127.0.0.1:8080/v1",
            timeout_seconds=900,
        )
        response = self._ok()
        response.json.return_value["choices"][0]["finish_reason"] = "stop"
        mock_client = AsyncMock()
        mock_client.post.return_value = response
        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=mock_client,
        ):
            await model.generate_with_tools(
                messages=[{"role": "user", "content": "x"}], tools=[]
            )
        assert mock_client.post.call_args.kwargs["timeout"].read == 900

    @pytest.mark.asyncio
    async def test_no_budget_keeps_the_pool_default(self) -> None:
        model = OpenAICompatibleModel(model_name="gpt-4o", api_key="k")
        mock_client = AsyncMock()
        mock_client.post.return_value = self._ok()
        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=mock_client,
        ):
            await model.generate_response("hi", role_prompt="x")
        assert "timeout" not in mock_client.post.call_args.kwargs

    @pytest.mark.asyncio
    async def test_timeout_names_the_model_and_the_budget(self) -> None:
        model = OpenAICompatibleModel(
            model_name="qwen3-8b",
            base_url="http://127.0.0.1:8080/v1",
            timeout_seconds=900,
        )
        mock_client = AsyncMock()
        mock_client.post.side_effect = httpx.ReadTimeout("")
        with (
            patch(
                "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
                return_value=mock_client,
            ),
            pytest.raises(RuntimeError, match="qwen3-8b.*900 s"),
        ):
            await model.generate_response("compile", role_prompt="x")

    def test_pool_timeout_replaces_only_read(self) -> None:
        """The operator's connect, write and pool numbers stay."""
        saved = HTTPConnectionPool._performance_config
        HTTPConnectionPool.configure(
            {"concurrency": {"request_timeout": {"connect": 3.0, "read": 180.0}}}
        )
        try:
            default = HTTPConnectionPool.request_timeout()
            budgeted = HTTPConnectionPool.request_timeout(read=900)
        finally:
            HTTPConnectionPool._performance_config = saved

        assert (default.connect, default.read) == (3.0, 180.0)
        assert (budgeted.connect, budgeted.read) == (3.0, 900)
        assert (budgeted.write, budgeted.pool) == (default.write, default.pool)


class TestGenerateResponseWithoutContent:
    """A null ``content`` on a plain text generation is a failed call."""

    @staticmethod
    def _post_returning(message: dict[str, Any]) -> AsyncMock:
        response = MagicMock()
        response.status_code = 200
        response.json.return_value = {"choices": [{"message": message}]}
        client = AsyncMock()
        client.post.return_value = response
        return client

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "message", [{"content": None}, {}, {"content": None, "tool_calls": []}]
    )
    async def test_a_missing_content_raises_instead_of_returning_none_text(
        self, message: dict[str, Any]
    ) -> None:
        model = OpenAICompatibleModel(model_name="m")
        client = self._post_returning(message)
        with (
            patch(
                "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
                return_value=client,
            ),
            pytest.raises(RuntimeError, match="no content"),
        ):
            await model.generate_response("Hello", role_prompt="x")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("choice", "expected", "absent"),
        [
            (
                {
                    "message": {"content": None, "reasoning_content": "hm"},
                    "finish_reason": "length",
                },
                ["finish_reason=length", "reasoning field present"],
                [],
            ),
            (
                {"message": {"content": None}},
                ["no reasoning field"],
                ["finish_reason"],
            ),
        ],
    )
    async def test_the_error_says_what_is_known(
        self, choice: dict[str, Any], expected: list[str], absent: list[str]
    ) -> None:
        model = OpenAICompatibleModel(model_name="m")
        response = MagicMock()
        response.status_code = 200
        response.json.return_value = {"choices": [choice]}
        client = AsyncMock()
        client.post.return_value = response
        with (
            patch(
                "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
                return_value=client,
            ),
            pytest.raises(RuntimeError) as raised,
        ):
            await model.generate_response("Hello", role_prompt="x")
        for text in expected:
            assert text in str(raised.value)
        for text in absent:
            assert text not in str(raised.value)

    @pytest.mark.asyncio
    async def test_an_empty_string_content_is_still_returned(self) -> None:
        model = OpenAICompatibleModel(model_name="m")
        client = self._post_returning({"content": ""})
        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=client,
        ):
            assert await model.generate_response("Hello", role_prompt="x") == ""


class TestFinishReasonInUsage:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("choice", "expected"),
        [
            ({"message": {"content": "a"}, "finish_reason": "length"}, "length"),
            ({"message": {"content": "a"}, "finish_reason": "stop"}, "stop"),
            ({"message": {"content": "a"}}, None),
        ],
    )
    async def test_the_reason_is_on_the_last_usage_record(
        self, choice: dict[str, Any], expected: str | None
    ) -> None:
        model = OpenAICompatibleModel(model_name="m")
        response = MagicMock()
        response.status_code = 200
        response.json.return_value = {"choices": [choice]}
        client = AsyncMock()
        client.post.return_value = response
        with patch(
            "llm_orc.models.openai_compat.HTTPConnectionPool.get_httpx_client",
            return_value=client,
        ):
            await model.generate_response("Hello", role_prompt="x")
        usage = model.get_last_usage()
        assert usage is not None
        assert usage.get("finish_reason") == expected
