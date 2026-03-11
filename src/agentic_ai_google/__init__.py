from __future__ import annotations

import os

import httpx
from dotenv import load_dotenv
from google.adk.agents.llm_agent import LlmAgent


def _web_search(query: str) -> str:
    """
    Synchronous web search helper. This will be exposed to the ADK agent as a tool.
    """
    url = "https://duckduckgo.com/html/"
    params = {"q": query}
    with httpx.Client(follow_redirects=True, timeout=10) as client:
        resp = client.get(url, params=params)
        resp.raise_for_status()

    text = resp.text
    parts = text.split('<a rel="nofollow" class="result__a" href="')
    lines: list[str] = []
    for part in parts[1:4]:
        href_end = part.find('"')
        title_start = part.find(">") + 1
        title_end = part.find("</a>")
        if href_end == -1 or title_start == -1 or title_end == -1:
            continue
        url_part = part[:href_end]
        title = part[title_start:title_end]
        title = title.replace("<b>", "").replace("</b>", "")
        lines.append(f"- {title} - {url_part}")
    return "\n".join(lines)


def _build_adk_agent() -> LlmAgent:
    """
    Build a Google ADK LlmAgent that mimics the other framework examples:
    - Uses a Gemini model
    - Has a web_search tool
    - Is instructed to produce research + implementation steps
    """
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GOOGLE_GENAI_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY or GOOGLE_GENAI_API_KEY is not set")

    # ADK reads the API key from the environment; no explicit configure call needed here.

    agent = LlmAgent(
        name="agentic_ai_researcher",
        model="gemini-2.5-flash",
        description=(
            "Researches tools, patterns, and best practices for building agentic AI "
            "applications, using web_search to gather up-to-date information."
        ),
        instructions=(
            "Given a topic, research how to build an agentic AI application for it. "
            "Use the web_search tool when it will help you find concrete frameworks, "
            "APIs, or recent best practices. Then produce:\n"
            "- A concise research summary (2–4 short paragraphs).\n"
            "- A bullet list of 3–6 implementation steps."
        ),
        tools=[_web_search],
    )
    return agent


def run_google_sdk_research(topic: str) -> str:
    """
    Minimal example using the Google Agent Development Kit (ADK).

    This constructs an LlmAgent with a web_search tool and asks it to research
    the given topic, mirroring the LangChain / LangGraph / CrewAI examples.
    """
    agent = _build_adk_agent()
    result = agent.run(topic)
    # result may be an object depending on ADK version; ensure we return text
    if isinstance(result, str):
        return result
    # Fall back to common attributes or repr
    return getattr(result, "text", None) or getattr(result, "content", None) or str(result)


