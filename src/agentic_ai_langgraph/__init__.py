from __future__ import annotations

import os
from typing import Annotated, TypedDict

import httpx
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.types import StreamWriter


class State(TypedDict):
    topic: str
    search_results: str
    summary: str


async def _web_search(query: str) -> str:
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


async def search_node(state: State) -> State:
    query = f"{state['topic']} agentic AI tools frameworks patterns"
    results = await _web_search(query)
    return {**state, "search_results": results}


async def summarize_node(
    state: State, writer: StreamWriter[Annotated[State, "state"]]
) -> State:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.2, api_key=api_key)

    prompt = f"""You are an agentic AI architect.

Topic: {state['topic']}

Raw search results:
{state['search_results']}

Produce:
- A concise research summary (2–4 short paragraphs).
- A bullet list of 3–6 implementation steps for an agentic app for this topic.
"""
    resp = await llm.ainvoke(prompt)
    summary = resp.content if isinstance(resp.content, str) else str(resp.content)
    new_state: State = {**state, "summary": summary}
    writer(new_state)
    return new_state


def _build_graph():
    workflow = StateGraph(State)
    workflow.add_node("search", search_node)
    workflow.add_node("summarize", summarize_node)

    workflow.set_entry_point("search")
    workflow.add_edge("search", "summarize")
    workflow.add_edge("summarize", END)

    return workflow.compile()


async def _run_langgraph_research_async(topic: str) -> str:
    graph = _build_graph()
    initial_state: State = {"topic": topic, "search_results": "", "summary": ""}

    final_state: State | None = None
    async for event in graph.astream(initial_state):
        if isinstance(event, dict) and "summary" in event:
            final_state = event  # type: ignore[assignment]

    if not final_state:
        return "No output from graph."

    return final_state["summary"]


def run_langgraph_research(topic: str) -> str:
    """
    Synchronous entry point you can call from Python code or a CLI.
    """
    import asyncio

    return asyncio.run(_run_langgraph_research_async(topic))

