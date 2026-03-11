from __future__ import annotations

import asyncio
from dataclasses import dataclass

from ..llm import get_llm
from ..tools import web_search_tool


SYSTEM_PROMPT = """You are a focused research assistant.

Given a topic and a set of raw web search results, you:
- extract the most relevant information,
- synthesize it into a concise, structured summary,
- highlight concrete steps or patterns for building agentic AI applications when relevant.

Write clearly, with short sections and bullet points where helpful.
"""


@dataclass
class ResearchAgent:
    """
    Very small "manual" agent that:
    - calls a search tool,
    - feeds the results plus the topic into the LLM,
    - returns a structured research summary.
    """

    async def run(self, topic: str) -> str:
        search_query = f"{topic} agentic AI tools frameworks patterns"
        search_results = await web_search_tool(search_query)

        prompt = f"""Topic: {topic}

Here are some noisy web search results:

{search_results}

Please produce a clear, opinionated research summary that:
- focuses on practical how-to for implementing agents,
- calls out any useful libraries or frameworks,
- suggests a simple starting point.
"""
        llm = get_llm()
        return llm.complete(prompt=prompt, system=SYSTEM_PROMPT)


def run_research_sync(topic: str) -> str:
    return asyncio.run(ResearchAgent().run(topic))

