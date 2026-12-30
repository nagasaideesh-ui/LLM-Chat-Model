"""Helper utilities for model configuration, history management, and cost estimation."""

from __future__ import annotations

import re
from typing import Any

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, clear, and beginner-friendly AI assistant. "
    "Provide accurate answers and concise summaries."
)

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_MAX_HISTORY_MESSAGES = 12  # 6 user + 6 assistant turns

# Configurable supported Gemini models and estimated standard paid-tier pricing
# (USD per 1M tokens). Google AI Studio also provides a limited free tier.
# Update these values if pricing changes.
MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "gemini-3.5-flash-lite": {
        "label": "Gemini 3.5 Flash-Lite (Recommended)",
        "description": "Fast, capable model recommended by Google for everyday chat.",
        "input_price_per_1m": 0.30,
        "output_price_per_1m": 2.50,
        "supports_temperature": True,
        "min_temperature": 0.0,
        "max_temperature": 2.0,
        "default_temperature": 0.7,
        "min_output_tokens": 128,
        "max_output_tokens_limit": 4096,
        "default_max_output_tokens": 1024,
        "supports_structured_outputs": True,
        "token_param": "max_completion_tokens",
    },
    "gemini-3.1-flash-lite": {
        "label": "Gemini 3.1 Flash-Lite",
        "description": "Lightweight, lower-cost option for quick responses.",
        "input_price_per_1m": 0.25,
        "output_price_per_1m": 1.50,
        "supports_temperature": True,
        "min_temperature": 0.0,
        "max_temperature": 2.0,
        "default_temperature": 0.7,
        "min_output_tokens": 128,
        "max_output_tokens_limit": 4096,
        "default_max_output_tokens": 1024,
        "supports_structured_outputs": True,
        "token_param": "max_completion_tokens",
    },
    "gemini-3.8-flash": {
        "label": "Gemini 3.8 Flash",
        "description": "Higher-capability model for complex reasoning and coding.",
        "input_price_per_1m": 1.50,
        "output_price_per_1m": 7.50,
        "supports_temperature": True,
        "min_temperature": 0.0,
        "max_temperature": 2.0,
        "default_temperature": 0.7,
        "min_output_tokens": 256,
        "max_output_tokens_limit": 4096,
        "default_max_output_tokens": 2048,
        "supports_structured_outputs": True,
        "token_param": "max_completion_tokens",
    },
}

_API_KEY_PATTERN = re.compile(
    r"(?:AQ\.[A-Za-z0-9_\-]{8,}|AIza[A-Za-z0-9_\-]{12,}|sk-[A-Za-z0-9_\-]{8,})"
)


def sanitize_error_message(message: str) -> str:
    """Redact anything that looks like an API key before displaying text."""
    return _API_KEY_PATTERN.sub("[REDACTED_KEY]", message or "")


def get_model_config(model_name: str) -> dict[str, Any]:
    """Return configuration for a supported model, raising ValueError if unknown."""
    if model_name not in MODEL_CONFIGS:
        supported = ", ".join(MODEL_CONFIGS.keys())
        raise ValueError(
            f"Model '{model_name}' is not in the supported list ({supported})."
        )
    return MODEL_CONFIGS[model_name]


def validate_model_parameters(
    model_name: str,
    temperature: float | None,
    max_output_tokens: int,
) -> dict[str, Any]:
    """Validate and normalize request parameters according to the selected model.

    Returns a dictionary ready to unpack into an OpenAI-compatible Chat Completions call.
    """
    config = get_model_config(model_name)
    params: dict[str, Any] = {"model": model_name}

    if config["supports_temperature"]:
        if temperature is None:
            temperature = config["default_temperature"]
        if not (config["min_temperature"] <= temperature <= config["max_temperature"]):
            raise ValueError(
                f"Temperature must be between {config['min_temperature']} "
                f"and {config['max_temperature']} for {model_name}."
            )
        params["temperature"] = float(temperature)

    min_tokens = int(config["min_output_tokens"])
    max_tokens = int(config["max_output_tokens_limit"])
    if not isinstance(max_output_tokens, int) or isinstance(max_output_tokens, bool):
        raise ValueError("Maximum output tokens must be a whole number.")
    if not (min_tokens <= max_output_tokens <= max_tokens):
        raise ValueError(
            f"Maximum output tokens must be between {min_tokens} and {max_tokens} "
            f"for {model_name}."
        )

    token_param = config.get("token_param", "max_completion_tokens")
    params[token_param] = max_output_tokens
    return params


def trim_conversation_history(
    history: list[dict[str, Any]],
    max_messages: int,
) -> list[dict[str, str]]:
    """Keep only the most recent valid user/assistant messages to control API cost.

    UI-only metadata (such as `summary`) is stripped before sending to the API.
    """
    if max_messages <= 0 or not history:
        return []

    cleaned: list[dict[str, str]] = []
    for msg in history:
        role = msg.get("role")
        content = msg.get("content")
        if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
            cleaned.append({"role": role, "content": content.strip()})

    return cleaned[-max_messages:]


def build_api_messages(
    system_prompt: str,
    history: list[dict[str, Any]],
    user_message: str,
    max_history_messages: int = DEFAULT_MAX_HISTORY_MESSAGES,
) -> list[dict[str, str]]:
    """Construct the messages list: system prompt, recent history, and new user turn."""
    messages: list[dict[str, str]] = []

    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})

    messages.extend(trim_conversation_history(history, max_history_messages))
    messages.append({"role": "user", "content": user_message.strip()})
    return messages


def estimate_api_cost(
    model_name: str,
    input_tokens: int,
    output_tokens: int,
) -> tuple[float, float, float]:
    """Estimate USD cost using configurable per-model paid-tier pricing.

    Returns (input_cost, output_cost, total_cost).
    """
    config = get_model_config(model_name)
    safe_input = max(0, int(input_tokens))
    safe_output = max(0, int(output_tokens))

    input_cost = (safe_input / 1_000_000) * float(config["input_price_per_1m"])
    output_cost = (safe_output / 1_000_000) * float(config["output_price_per_1m"])
    return input_cost, output_cost, input_cost + output_cost


def format_cost(cost_usd: float) -> str:
    """Format a USD cost clearly, preserving precision for very small API calls."""
    if cost_usd <= 0:
        return "$0.0000"
    if cost_usd < 0.01:
        return f"${cost_usd:.6f}"
    return f"${cost_usd:.4f}"
