"""Google Gemini API integration (via OpenAI-compatible SDK), structured outputs, and error handling."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)
from pydantic import BaseModel, Field, ValidationError

from utils.helpers import (
    DEFAULT_MAX_HISTORY_MESSAGES,
    GEMINI_OPENAI_BASE_URL,
    build_api_messages,
    get_model_config,
    sanitize_error_message,
    validate_model_parameters,
)

_PLACEHOLDER_MARKERS = (
    "your_api_key_here",
    "your_gemini_api_key_here",
    "your-gemini-api-key",
    "replace_with_",
)


class StructuredChatResponse(BaseModel):
    """Structured schema enforced for every assistant reply."""

    answer: str = Field(
        ...,
        min_length=1,
        description="The main clear, helpful response to the user's message.",
    )
    summary: str = Field(
        ...,
        min_length=1,
        description="A brief 1 to 2 sentence summary of the main answer.",
    )


@dataclass(frozen=True)
class LLMResult:
    """Container for a parsed assistant reply and actual API token usage."""

    answer: str
    summary: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    model: str


class LLMServiceError(Exception):
    """Safe, user-friendly exception that never exposes secrets or stack traces."""

    def __init__(self, user_message: str, error_type: str = "unexpected_error") -> None:
        super().__init__(user_message)
        self.user_message = sanitize_error_message(user_message)
        self.error_type = error_type


def _is_placeholder_key(value: str) -> bool:
    """Return True if the configured API key is still an unedited template value."""
    lowered = value.strip().lower()
    return any(marker in lowered for marker in _PLACEHOLDER_MARKERS)


def resolve_api_key(streamlit_secrets: Any = None) -> tuple[str | None, str]:
    """Read GEMINI_API_KEY from environment variables or Streamlit secrets.

    Returns (api_key_or_none, status_message_or_source).
    Checks:
      1. Environment variable GEMINI_API_KEY (including values loaded from .env)
      2. Streamlit secrets (for local .streamlit/secrets.toml or cloud deployment)
    """
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key:
        if _is_placeholder_key(env_key):
            return None, "placeholder"
        return env_key, "environment"

    secrets = streamlit_secrets
    if secrets is None:
        try:
            import streamlit as st

            secrets = st.secrets
        except Exception:
            secrets = None

    if secrets is not None:
        try:
            secret_key = secrets["GEMINI_API_KEY"]
        except Exception:
            secret_key = None

        if isinstance(secret_key, str) and secret_key.strip():
            cleaned = secret_key.strip()
            if _is_placeholder_key(cleaned):
                return None, "placeholder"
            return cleaned, "streamlit_secrets"

    return None, "missing"


def parse_structured_response(raw_content: str | None) -> StructuredChatResponse:
    """Parse and validate a raw JSON string into StructuredChatResponse."""
    if not raw_content or not raw_content.strip():
        raise LLMServiceError(
            "The AI returned an empty response instead of the expected structured format. "
            "Please try sending your message again.",
            error_type="structured_output",
        )

    cleaned = raw_content.strip()
    # Handle markdown code fences if a model ever wraps JSON in ```json ... ```
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            cleaned = "\n".join(lines[1:-1]).strip()

    try:
        return StructuredChatResponse.model_validate_json(cleaned)
    except (ValidationError, json.JSONDecodeError, ValueError) as exc:
        raise LLMServiceError(
            "The AI response did not match the expected structured format (answer and summary). "
            "Try increasing Maximum Output Tokens in the sidebar and sending your message again.",
            error_type="structured_output",
        ) from exc


def _create_client(api_key: str) -> OpenAI:
    """Create a configured OpenAI SDK client pointed at Gemini's OpenAI-compatible endpoint."""
    return OpenAI(
        api_key=api_key,
        base_url=GEMINI_OPENAI_BASE_URL,
        timeout=30.0,
        max_retries=2,
    )


def _handle_rate_limit_error(exc: RateLimitError) -> LLMServiceError:
    """Distinguish quota exhaustion errors from temporary rate limit errors."""
    raw_msg = str(exc).lower()
    err_code = getattr(exc, "code", "") or ""
    if (
        "insufficient_quota" in raw_msg
        or "insufficient_quota" in str(err_code).lower()
        or "quota" in raw_msg
        or "billing" in raw_msg
    ):
        return LLMServiceError(
            "Your Gemini API quota has been exceeded. Please check your usage limits "
            "in Google AI Studio / Google Cloud, then try again.",
            error_type="quota_exceeded",
        )

    return LLMServiceError(
        "You have hit the Gemini API rate limit. Please wait a few seconds and try again.",
        error_type="rate_limit",
    )


def _handle_bad_request_error(exc: BadRequestError, model_name: str) -> LLMServiceError:
    """Map BadRequestError to a clear message without leaking sensitive details."""
    raw_msg = str(exc).lower()
    if "api key" in raw_msg or "api_key_invalid" in raw_msg:
        return LLMServiceError(
            "Authentication failed. Your Gemini API key appears to be invalid or revoked. "
            "Please double-check your key configuration.",
            error_type="invalid_api_key",
        )

    if any(
        hint in raw_msg
        for hint in ("temperature", "max_tokens", "max_completion_tokens", "unsupported", "parameter")
    ):
        return LLMServiceError(
            f"One of the selected parameters is not supported by '{model_name}'. "
            "Try adjusting temperature, maximum output tokens, or switching models.",
            error_type="unsupported_parameter",
        )

    if "model" in raw_msg and ("not found" in raw_msg or "does not exist" in raw_msg):
        return LLMServiceError(
            f"The selected model '{model_name}' is not available for this API key. "
            "Please select a different model in the sidebar.",
            error_type="unsupported_parameter",
        )

    return LLMServiceError(
        "The request could not be processed with the current settings. "
        "Try shortening your message or adjusting the sidebar settings.",
        error_type="bad_request",
    )


def generate_chat_response(
    *,
    api_key: str | None,
    model_name: str,
    system_prompt: str,
    history: list[dict[str, Any]],
    user_message: str,
    temperature: float | None = 0.7,
    max_output_tokens: int = 1024,
    max_history_messages: int = DEFAULT_MAX_HISTORY_MESSAGES,
    client: Any = None,
) -> LLMResult:
    """Send a conversation to Gemini and return a validated structured response.

    Uses Pydantic structured output (`StructuredChatResponse`) via the OpenAI
    Python SDK pointed at Gemini's official OpenAI-compatible endpoint.
    """
    if not api_key or not api_key.strip() or _is_placeholder_key(api_key):
        raise LLMServiceError(
            "Gemini API key is missing or still set to a placeholder. "
            "Add your real key to `.env` or `.streamlit/secrets.toml` and restart the app.",
            error_type="missing_api_key",
        )

    if not user_message or not user_message.strip():
        raise LLMServiceError(
            "Please enter a message before clicking Send.",
            error_type="empty_message",
        )

    try:
        model_config = get_model_config(model_name)
        request_params = validate_model_parameters(
            model_name=model_name,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
    except ValueError as exc:
        raise LLMServiceError(str(exc), error_type="unsupported_parameter") from exc

    if not model_config.get("supports_structured_outputs", True):
        raise LLMServiceError(
            f"The model '{model_name}' does not support structured output mode in this app.",
            error_type="unsupported_parameter",
        )

    structured_instruction = (
        "Always respond using the required structure with a clear 'answer' "
        "and a concise 1 to 2 sentence 'summary'."
    )
    combined_system_prompt = (
        f"{system_prompt.strip()}\n\n{structured_instruction}"
        if system_prompt and system_prompt.strip()
        else structured_instruction
    )

    api_messages = build_api_messages(
        system_prompt=combined_system_prompt,
        history=history,
        user_message=user_message,
        max_history_messages=max_history_messages,
    )

    active_client = client if client is not None else _create_client(api_key.strip())
    parse_fn = (
        getattr(getattr(active_client, "chat", None), "completions", None)
        and getattr(active_client.chat.completions, "parse", None)
    ) or active_client.beta.chat.completions.parse

    try:
        completion = parse_fn(
            messages=api_messages,
            response_format=StructuredChatResponse,
            **request_params,
        )
    except AuthenticationError as exc:
        raise LLMServiceError(
            "Authentication failed. Your Gemini API key appears to be invalid or revoked. "
            "Please double-check your key configuration.",
            error_type="invalid_api_key",
        ) from exc
    except RateLimitError as exc:
        raise _handle_rate_limit_error(exc) from exc
    except APITimeoutError as exc:
        raise LLMServiceError(
            "The request timed out while waiting for the Gemini API. Please try again in a moment.",
            error_type="timeout",
        ) from exc
    except APIConnectionError as exc:
        raise LLMServiceError(
            "Unable to connect to the Gemini API. Please check your internet connection "
            "and try again.",
            error_type="connection_error",
        ) from exc
    except BadRequestError as exc:
        raise _handle_bad_request_error(exc, model_name) from exc
    except APIStatusError as exc:
        status_code = getattr(exc, "status_code", "unknown")
        if status_code in (401, 403):
            raise LLMServiceError(
                "Authentication failed or access was denied. Please check that your Gemini "
                "API key is valid and enabled for the Gemini API.",
                error_type="invalid_api_key",
            ) from exc
        if status_code == 404:
            raise LLMServiceError(
                f"The selected model '{model_name}' is not available for your API key. "
                "Please switch to a different model in the sidebar.",
                error_type="unsupported_parameter",
            ) from exc
        if status_code == 503:
            raise LLMServiceError(
                f"The model '{model_name}' is temporarily experiencing high demand. "
                "Please try again in a moment or switch to another model in the sidebar.",
                error_type="rate_limit",
            ) from exc
        raise LLMServiceError(
            f"The Gemini API returned an error (status {status_code}). Please try again shortly.",
            error_type="api_status_error",
        ) from exc
    except OpenAIError as exc:
        raise LLMServiceError(
            "An error occurred while communicating with the Gemini API. Please try again.",
            error_type="openai_error",
        ) from exc
    except Exception as exc:
        raise LLMServiceError(
            "An unexpected error occurred while generating the response. Please try again.",
            error_type="unexpected_error",
        ) from exc

    if not getattr(completion, "choices", None):
        raise LLMServiceError(
            "The AI returned no response choices. Please try again.",
            error_type="structured_output",
        )

    choice = completion.choices[0]
    message = choice.message

    if getattr(choice, "finish_reason", None) == "length":
        raise LLMServiceError(
            "The structured response was cut off before finishing. "
            "Increase Maximum Output Tokens in the sidebar and try again.",
            error_type="structured_output",
        )

    refusal = getattr(message, "refusal", None)
    if refusal:
        raise LLMServiceError(
            "The assistant could not fulfill that request due to content safety guidelines. "
            "Please try rephrasing your question.",
            error_type="refusal",
        )

    parsed = getattr(message, "parsed", None)
    if isinstance(parsed, StructuredChatResponse):
        structured = parsed
    else:
        structured = parse_structured_response(getattr(message, "content", None))

    usage = getattr(completion, "usage", None)
    input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    total_tokens = int(
        getattr(usage, "total_tokens", input_tokens + output_tokens)
        or (input_tokens + output_tokens)
    )

    return LLMResult(
        answer=structured.answer.strip(),
        summary=structured.summary.strip(),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        model=model_name,
    )
