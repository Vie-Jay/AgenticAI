from __future__ import annotations

import os

import httpx
from crewai import Agent, Task, Crew, Process
from dotenv import load_dotenv
from langchain.tools import Tool
from langchain_openai import ChatOpenAI


def _web_search(query: str) -> str:
    """
    Simple synchronous web search helper, similar to the tools used in the
    LangChain and LangGraph examples.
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


def _build_crewai_crew() -> Crew:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.2, api_key=api_key)

    web_search_tool = Tool(
        name="web_search",
        func=_web_search,
        description="Search the web for recent information about a topic.",
    )

    researcher = Agent(
        role="Agentic AI researcher",
        goal=(
            "Research tools, patterns, and best practices for agentic AI apps, "
            "using web_search when helpful."
        ),
        backstory="You are experienced with modern LLM frameworks and orchestration patterns.",
        verbose=False,
        allow_delegation=False,
        llm=llm,
        tools=[web_search_tool],
    )

    task = Task(
        description=(
            "Research how to build an agentic AI application for the following topic. "
            "Use the web_search tool to gather up-to-date information when useful. "
            "Summarize key tools, frameworks, and a 3–6 step build plan.\n\n"
            "Topic: {{topic}}\n"
        ),
        agent=researcher,
        expected_output=(
            "A short written report with sections:\n"
            "- Overview\n- Recommended stack\n- Step-by-step implementation plan"
        ),
    )

    crew = Crew(
        agents=[researcher],
        tasks=[task],
        process=Process.sequential,
        verbose=False,
    )
    return crew


def run_crewai_research(topic: str) -> str:
    """
    CrewAI example: a single researcher agent with a web_search tool and one task.
    """
    crew = _build_crewai_crew()
    result = crew.kickoff(inputs={"topic": topic})
    return str(result)


