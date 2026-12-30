"""Utility modules for the AI Chat Assistant application."""

from utils.helpers import (
    DEFAULT_MAX_HISTORY_MESSAGES,
    DEFAULT_SYSTEM_PROMPT,
    MODEL_CONFIGS,
    build_api_messages,
    estimate_api_cost,
    format_cost,
    trim_conversation_history,
    validate_model_parameters,
)
from utils.llm import (
    LLMResult,
    LLMServiceError,
    StructuredChatResponse,
    generate_chat_response,
    parse_structured_response,
    resolve_api_key,
)

__all__ = [
    "DEFAULT_MAX_HISTORY_MESSAGES",
    "DEFAULT_SYSTEM_PROMPT",
    "MODEL_CONFIGS",
    "LLMResult",
    "LLMServiceError",
    "StructuredChatResponse",
    "build_api_messages",
    "estimate_api_cost",
    "format_cost",
    "generate_chat_response",
    "parse_structured_response",
    "resolve_api_key",
    "trim_conversation_history",
    "validate_model_parameters",
]
