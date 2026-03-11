from __future__ import annotations

import os

import httpx
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.runnables import RunnableParallel, RunnablePassthrough


@tool
async def web_search(query: str) -> str:
    """Search the web for recent information about a topic."""
    url = "https://duckduckgo.com/html/"
    params = {"q": query}
    async with httpx.AsyncClient(follow_redirects=True, timeout=10) as client:
        resp = await client.get(url, params=params)
        resp.raise_for_status()
    text = resp.text
    parts = text.split('<a rel="nofollow" class="result__a" href="')
    lines = []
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


def _build_chain():
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.2, api_key=api_key)

    @RunnableParallel
    def gather(topic: str):
        return {
            "topic": topic,
            "search_results": web_search.ainvoke(topic),
        }

    def format_prompt(inputs: dict) -> str:
        return f"""You are an agentic AI architect.

Topic: {inputs['topic']}

Raw search results:
{inputs['search_results']}

Produce:
- A concise research summary (2–4 short paragraphs).
- A bullet list of 3–6 implementation steps for an agentic app for this topic.
"""

    chain = (
        RunnablePassthrough()
        | gather
        | (lambda x: format_prompt(x))
        | llm
        | (lambda m: m.content if isinstance(m.content, str) else str(m.content))
    )
    return chain


def run_langchain_research(topic: str) -> str:
    """
    Simple LangChain-based research flow: tool call + LLM summarization.
    """
    chain = _build_chain()
    return chain.invoke(topic)

