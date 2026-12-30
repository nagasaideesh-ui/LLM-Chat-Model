"""AI Chat Assistant built with Python, Streamlit, Pydantic, and the Gemini API."""

from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv

from utils.helpers import (
    DEFAULT_MAX_HISTORY_MESSAGES,
    DEFAULT_MODEL,
    DEFAULT_SYSTEM_PROMPT,
    MODEL_CONFIGS,
    estimate_api_cost,
    format_cost,
)
from utils.llm import LLMServiceError, generate_chat_response, resolve_api_key

# Load environment variables from a local .env file if present (safe no-op if absent).
load_dotenv()

# ---------------------------------------------------------------------------
# Page Configuration & Minimal Styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="AI Chat Assistant",
    page_icon="💬",
    layout="centered",
    initial_sidebar_state="auto",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 820px;
    }
    .app-subtitle {
        color: #9DA7B3;
        font-size: 0.98rem;
        margin-top: -0.6rem;
        margin-bottom: 1.2rem;
    }
    .stChatMessage {
        border-radius: 12px;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.35rem;
    }
    .sidebar-note {
        font-size: 0.8rem;
        color: #9DA7B3;
        line-height: 1.4;
    }
    @media (max-width: 640px) {
        .block-container {
            padding-top: 1.2rem;
            padding-left: 1rem;
            padding-right: 1rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Session State Helpers
# ---------------------------------------------------------------------------

def init_session_state() -> None:
    """Initialize chat history and token/cost counters once per session."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "total_input_tokens" not in st.session_state:
        st.session_state.total_input_tokens = 0
    if "total_output_tokens" not in st.session_state:
        st.session_state.total_output_tokens = 0
    if "total_estimated_cost" not in st.session_state:
        st.session_state.total_estimated_cost = 0.0
    if "last_usage" not in st.session_state:
        st.session_state.last_usage = None
    if "last_error" not in st.session_state:
        st.session_state.last_error = None


def clear_conversation() -> None:
    """Reset conversation messages, usage counters, and displayed errors."""
    st.session_state.messages = []
    st.session_state.total_input_tokens = 0
    st.session_state.total_output_tokens = 0
    st.session_state.total_estimated_cost = 0.0
    st.session_state.last_usage = None
    st.session_state.last_error = None


def render_setup_instructions(status: str) -> None:
    """Show beginner-friendly API key setup guidance without crashing the app."""
    if status == "placeholder":
        st.warning(
            "Your `GEMINI_API_KEY` is still set to a placeholder value. "
            "Replace it with your real Gemini API key to start chatting."
        )
    else:
        st.warning(
            "Gemini API key not found. You can explore the interface now, "
            "and follow the steps below to connect your API key."
        )

    with st.expander("How to configure your Gemini API key", expanded=True):
        st.markdown(
            """
**Option 1 — Local `.env` file (recommended for local development):**
1. Copy `.env.example` to a new file named `.env` in the project folder.
2. Add your key from [Google AI Studio](https://aistudio.google.com/apikey):
```env
GEMINI_API_KEY=your-real-gemini-api-key
```
3. Restart the app with `streamlit run app.py`.

**Option 2 — Streamlit secrets (recommended for Streamlit Community Cloud):**
Create `.streamlit/secrets.toml` locally (or open **Settings → Secrets** on Streamlit Cloud) and add:
```toml
GEMINI_API_KEY = "your-real-gemini-api-key"
```

*Security reminder: Never hardcode or commit your real API key to GitHub.*
            """
        )


# ---------------------------------------------------------------------------
# Initialize App State & API Key
# ---------------------------------------------------------------------------

init_session_state()
api_key, key_status = resolve_api_key(streamlit_secrets=st.secrets)


# ---------------------------------------------------------------------------
# Sidebar Settings & Usage Dashboard
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Settings")

    model_names = list(MODEL_CONFIGS.keys())
    default_index = model_names.index(DEFAULT_MODEL) if DEFAULT_MODEL in model_names else 0
    selected_model = st.selectbox(
        "Model",
        options=model_names,
        index=default_index,
        format_func=lambda name: MODEL_CONFIGS[name]["label"],
        help="Choose which Gemini model generates your replies.",
    )
    model_cfg = MODEL_CONFIGS[selected_model]
    st.caption(
        f"{model_cfg['description']}  \n"
        f"Pricing est.: ${model_cfg['input_price_per_1m']:.2f} / 1M input, "
        f"${model_cfg['output_price_per_1m']:.2f} / 1M output tokens."
    )

    system_prompt = st.text_area(
        "Custom System Instructions",
        value=DEFAULT_SYSTEM_PROMPT,
        height=110,
        help="Tell the assistant how to behave, its tone, or its area of focus.",
    )

    if model_cfg["supports_temperature"]:
        temperature = st.slider(
            "Temperature",
            min_value=float(model_cfg["min_temperature"]),
            max_value=float(model_cfg["max_temperature"]),
            value=float(model_cfg["default_temperature"]),
            step=0.1,
            help="Lower values give focused answers; higher values make replies more creative.",
        )
    else:
        temperature = None
        st.caption("Temperature is managed automatically by the selected model.")

    max_output_tokens = st.slider(
        "Maximum Output Tokens",
        min_value=int(model_cfg["min_output_tokens"]),
        max_value=int(model_cfg["max_output_tokens_limit"]),
        value=int(model_cfg["default_max_output_tokens"]),
        step=64,
        help="Limits the length and cost of each assistant response.",
    )

    max_history_messages = st.slider(
        "Recent Messages Sent (Memory Limit)",
        min_value=2,
        max_value=30,
        value=DEFAULT_MAX_HISTORY_MESSAGES,
        step=2,
        help=(
            "Limits how many recent user/assistant messages are sent with each API "
            "request to prevent unlimited history from increasing API costs."
        ),
    )

    st.button(
        "Clear Conversation",
        on_click=clear_conversation,
        use_container_width=True,
        key="sidebar_clear_btn",
    )

    st.divider()
    st.subheader("Usage & Estimated Cost")

    col_in, col_out = st.columns(2)
    with col_in:
        st.metric("Input Tokens", f"{st.session_state.total_input_tokens:,}")
    with col_out:
        st.metric("Output Tokens", f"{st.session_state.total_output_tokens:,}")

    st.metric(
        "Estimated API Cost",
        format_cost(st.session_state.total_estimated_cost),
    )

    if st.session_state.last_usage:
        last = st.session_state.last_usage
        st.caption(
            f"Last reply ({last['model']}): {last['input_tokens']:,} input + "
            f"{last['output_tokens']:,} output = {last['total_tokens']:,} tokens "
            f"(est. {format_cost(last['cost'])})."
        )

    st.markdown(
        '<p class="sidebar-note">Note: The displayed cost is an estimate based on '
        "configurable paid-tier per-model token pricing. Google AI Studio also "
        "offers a free tier; check your Google AI Studio / Cloud dashboard for "
        "official billing.</p>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main Chat Interface
# ---------------------------------------------------------------------------

st.title("AI Chat Assistant")
st.markdown(
    '<p class="app-subtitle">Powered by Gemini API · Structured answers with expandable '
    "summaries, memory control, and live token tracking.</p>",
    unsafe_allow_html=True,
)

if api_key is None:
    render_setup_instructions(key_status)
else:
    source_label = (
        "environment variable" if key_status == "environment" else "Streamlit secrets"
    )
    st.caption(f"API key configured via {source_label} · Model: `{selected_model}`")

# Render welcome message or conversation history.
if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.markdown(
            "Welcome! I'm your **AI Chat Assistant**. Ask me a question below to get "
            "started. Each reply includes a clear answer and an optional expandable "
            "summary. You can customize my instructions, model, and memory limit in "
            "the sidebar."
        )
else:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("summary"):
                with st.expander("View Summary"):
                    st.write(msg["summary"])

# Show any error from the most recent submission clearly and safely.
if st.session_state.last_error:
    st.error(st.session_state.last_error)

# Message input form with Send button + adjacent Clear Chat button.
st.divider()
form_col, clear_col = st.columns([5, 1.2], vertical_alignment="bottom")

with form_col:
    with st.form(key="chat_form", clear_on_submit=True):
        input_col, send_col = st.columns([4.2, 1], vertical_alignment="bottom")
        with input_col:
            user_input = st.text_input(
                "Your message",
                placeholder="Type your message here...",
                label_visibility="collapsed",
                disabled=(api_key is None),
            )
        with send_col:
            send_clicked = st.form_submit_button(
                "Send",
                type="primary",
                use_container_width=True,
                disabled=(api_key is None),
            )

with clear_col:
    st.button(
        "Clear Chat",
        on_click=clear_conversation,
        use_container_width=True,
        key="main_clear_btn",
    )

# Handle message submission.
if send_clicked:
    st.session_state.last_error = None
    cleaned_message = (user_input or "").strip()

    if not cleaned_message:
        st.warning("Please type a message before clicking Send.")
    elif api_key is None:
        st.session_state.last_error = (
            "Please configure your GEMINI_API_KEY before sending a message."
        )
        st.rerun()
    else:
        with st.spinner("Generating response..."):
            try:
                result = generate_chat_response(
                    api_key=api_key,
                    model_name=selected_model,
                    system_prompt=system_prompt,
                    history=st.session_state.messages,
                    user_message=cleaned_message,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    max_history_messages=max_history_messages,
                )
            except LLMServiceError as exc:
                st.session_state.last_error = exc.user_message
                st.rerun()
            except Exception:
                st.session_state.last_error = (
                    "An unexpected application error occurred. Please try again."
                )
                st.rerun()

        _, _, turn_cost = estimate_api_cost(
            model_name=result.model,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
        )

        st.session_state.messages.append(
            {"role": "user", "content": cleaned_message}
        )
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result.answer,
                "summary": result.summary,
            }
        )
        st.session_state.total_input_tokens += result.input_tokens
        st.session_state.total_output_tokens += result.output_tokens
        st.session_state.total_estimated_cost += turn_cost
        st.session_state.last_usage = {
            "model": result.model,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "total_tokens": result.total_tokens,
            "cost": turn_cost,
        }
        st.rerun()
