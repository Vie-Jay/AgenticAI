## AgenticAI

A playground for building agentic AI applications in Python.

This repo contains:

- **Core vanilla agents** in `src/agentic_ai` that use only an LLM client and a few helpers.
- **Framework-based example packages** alongside the core:
  - `src/agentic_ai_langgraph` – LangGraph-based example
  - `src/agentic_ai_langchain` – LangChain-based example
  - `src/agentic_ai_crewai` – CrewAI-based example
  - `src/agentic_ai_google` – Google AI Python SDK (Gemini) example

### Prerequisites

- Python 3.11+ (recommended)
- An API key for an LLM provider (e.g. OpenAI).

Set your API key as an environment variable before running anything, for example:

```bash
export OPENAI_API_KEY="sk-..."
```

You can also create a `.env` file at the project root:

```bash
OPENAI_API_KEY=sk-...
```

### Install dependencies (core vanilla agents)

From the repo root:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

### Run a simple research agent

```bash
python cli.py research "How to build an agentic AI app for note-taking?"
```

You should see a short, LLM-generated research summary.

### Project layout

- `requirements.txt` – core dependencies, including optional frameworks.
- `cli.py` – command line entry point to run core agents and workflows.
- `src/agentic_ai/`
  - `config.py` – configuration (model names, environment handling).
  - `llm.py` – thin wrapper around the LLM client.
  - `tools/` – reusable tools an agent can call.
  - `agents/` – definitions of different agents.
  - `workflows/` – multi-step flows that orchestrate agents and tools.
- Framework example packages:
  - `src/agentic_ai_langgraph` – `run_langgraph_research(topic)`
  - `src/agentic_ai_langchain` – `run_langchain_research(topic)`
  - `src/agentic_ai_crewai` – `run_crewai_research(topic)`
  - `src/agentic_ai_google` – `run_google_sdk_research(topic)`


