# AI Chat Assistant (Gemini API)

A beginner-friendly **AI Chat Application** built with **Python**, **Streamlit**, **Pydantic**, and the **Google Gemini API** (using the OpenAI Python SDK via Gemini's official OpenAI-compatible endpoint) for the *LLM APIs & Application Development* college internship module.

- **Author:** P. Nagasaideesh
- **GitHub Repository:** [https://github.com/nagasaideesh-ui/LLM-Chat-Model](https://github.com/nagasaideesh-ui/LLM-Chat-Model)
- **Live Website (Netlify):** [https://nagasaideesh-ai-chat.netlify.app](https://nagasaideesh-ai-chat.netlify.app)

---

## Features

- **Modern Dark-Theme Chat UI** — Clean, responsive chatbot interface built with Streamlit's built-in components.
- **Conversation History Management** — Stores chat history in `st.session_state` and limits how many recent messages are sent per API call to control costs.
- **Custom System Instructions** — Customize the assistant's tone, role, and behavior right from the sidebar.
- **Configurable Gemini Models** — Switch between supported models (`gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `gemini-3.8-flash`) with parameter validation per model.
- **Adjustable Model Parameters** — Control `temperature` and maximum output tokens with sliders.
- **Structured AI Responses** — Uses Pydantic (`StructuredChatResponse`) with Structured Outputs so every reply returns an `answer` and an optional expandable `summary` (no raw JSON shown to users).
- **Token Usage & Cost Estimation** — Tracks total input tokens, total output tokens, and estimated USD cost using configurable paid-tier per-model pricing.
- **Robust Error Handling** — Friendly error messages for missing/invalid API keys, rate limits, quota errors, network issues, unsupported parameters, invalid structured responses, and unexpected errors.
- **Secure API Key Handling** — Reads `GEMINI_API_KEY` from environment variables (`.env`) or Streamlit secrets (`.streamlit/secrets.toml`). Never hardcodes or exposes keys.

---

## Technologies Used

- **Python** — Core programming language
- **Streamlit** — Web interface and session state management
- **OpenAI Python SDK** — Connects to Gemini's official OpenAI-compatible endpoint (`https://generativelanguage.googleapis.com/v1beta/openai/`)
- **Google Gemini API** — LLM inference and structured outputs
- **Pydantic** — Schema definition and validation for structured responses
- **python-dotenv** — Loads local environment variables from `.env`

---

## Project Folder Structure

```text
ai-chat-application/
├── app.py                   # Main Streamlit web application
├── requirements.txt         # Python dependencies
├── .env.example             # Template for environment variables
├── .gitignore               # Excludes secrets, virtual environments, and cache files
├── README.md                # Project documentation
├── .streamlit/
│   └── config.toml          # Streamlit dark theme configuration
└── utils/
    ├── __init__.py          # Package exports
    ├── llm.py               # Gemini API integration, structured outputs, error handling
    └── helpers.py           # Model configs, parameter validation, history trimming, cost estimator
```

---

## How to Get a Gemini API Key

1. Sign in to [Google AI Studio](https://aistudio.google.com/apikey).
2. Click **Create API key** and copy your key immediately.
3. **Keep your key private.** Never paste it into code files or upload it to GitHub.

---

## Local Installation & Setup

### 1. Open the project folder

```powershell
cd ai-chat-application
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure your environment variable

Copy `.env.example` to `.env`:

**Windows (PowerShell):**

```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**

```bash
cp .env.example .env
```

Open `.env` and replace `your_gemini_api_key_here` with your real Gemini API key:

```env
GEMINI_API_KEY=your-real-gemini-api-key
```

*(Alternatively, you can create `.streamlit/secrets.toml` with `GEMINI_API_KEY = "your-real-gemini-api-key"`.)*

### 5. Run the application locally

```bash
streamlit run app.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`).

---

## Deploying to Streamlit Community Cloud

1. Push this project to a GitHub repository (making sure `.env` and `.streamlit/secrets.toml` are **not** committed).
2. Go to [Streamlit Community Cloud](https://share.streamlit.io/) and sign in with your GitHub account.
3. Click **Create app** (or **New app**).
4. Select your repository (`LLM-Chat-Model`), branch (usually `main`), and set the main file path to `app.py`.
5. Open **Advanced settings** (or **Settings → Secrets** after creating the app) and add:
   ```toml
   GEMINI_API_KEY = "your-real-gemini-api-key"
   ```
6. Click **Deploy!** and wait for the build to finish.
7. Test the live URL by sending a message and verifying the response, expandable summary, and token counters.

---

## How Key Concepts Work

### Conversation History Management
Streamlit reruns `app.py` on every interaction, so chat messages are stored inside `st.session_state.messages`. Before every API call, `build_api_messages()` sends:
1. The system instruction message (`role: "system"`),
2. The most recent user/assistant messages up to the sidebar **Recent Messages Sent (Memory Limit)** slider (UI-only fields like `summary` are excluded), and
3. The new user message (`role: "user"`).

Trimming older turns prevents unlimited conversation history from inflating token usage and API costs.

### Structured Responses
The app defines a Pydantic model (`StructuredChatResponse`) in `utils/llm.py` containing two fields:
- `answer` — the complete, helpful response displayed in the chat bubble.
- `summary` — a short 1–2 sentence takeaway shown inside an expandable **View Summary** panel.

The SDK validates the output automatically before displaying it. Raw JSON is never shown to the user.

### Token Usage and Estimated Cost
After each successful Gemini API call, the app reads the actual `prompt_tokens` (input) and `completion_tokens` (output) returned in `completion.usage`. It estimates USD cost using the configurable paid-tier rates defined in `MODEL_CONFIGS` inside `utils/helpers.py`.

> **Disclaimer:** Displayed costs are paid-tier estimates for educational purposes. Google AI Studio also offers a limited free tier with rate limits. Always check Google AI Studio / Google Cloud for official usage and billing.

---

## Limitations

- Requires a valid Gemini API key with access to the selected Gemini model.
- Conversation history is stored in browser session memory and resets when the page is refreshed or cleared.
- Does not yet stream tokens word-by-word (displays a loading spinner while generating).
- Single-user session app without login/authentication or database persistence.

## Future Improvements

- Add streaming responses for faster perceived latency.
- Export conversations as Markdown or PDF.
- Persist chat threads with SQLite or another database.
- Support file uploads (PDF/TXT Q&A) using Retrieval-Augmented Generation (RAG).
- Add automated unit tests with pytest and GitHub Actions CI.

---

## Screenshots

- *Main chat interface:* `![Main Chat Interface](docs/screenshots/chat-home.png)` *(placeholder — add after capturing)*
- *Sidebar settings & token tracking:* `![Sidebar Settings](docs/screenshots/sidebar-settings.png)` *(placeholder — add after capturing)*
- *Structured response with expandable summary:* `![Expandable Summary](docs/screenshots/structured-summary.png)` *(placeholder — add after capturing)*

---

## Author

**P. Nagasaideesh**  
College Internship Module: *LLM APIs & Application Development*
