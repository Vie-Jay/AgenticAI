from __future__ import annotations

from dataclasses import dataclass

import httpx


@dataclass
class WebSearchResult:
    title: str
    url: str
    snippet: str


async def _duckduckgo_search(query: str, max_results: int = 5) -> list[WebSearchResult]:
    """
    Extremely lightweight search helper using DuckDuckGo's lite HTML page.

    This is intentionally simple and not meant to be production-grade, just a
    quick way to give the agent some external information.
    """
    url = "https://duckduckgo.com/html/"
    params = {"q": query}
    async with httpx.AsyncClient(follow_redirects=True, timeout=10) as client:
        resp = await client.get(url, params=params)
        resp.raise_for_status()

    # Naive parsing to keep dependencies minimal
    results: list[WebSearchResult] = []
    text = resp.text
    parts = text.split('<a rel="nofollow" class="result__a" href="')
    for part in parts[1 : max_results + 1]:
        href_end = part.find('"')
        title_start = part.find(">") + 1
        title_end = part.find("</a>")
        if href_end == -1 or title_start == -1 or title_end == -1:
            continue
        url_part = part[:href_end]
        title = part[title_start:title_end]
        # strip HTML tags from title in a naive way
        title = title.replace("<b>", "").replace("</b>", "")
        snippet = ""
        results.append(WebSearchResult(title=title, url=url_part, snippet=snippet))

    return results


async def web_search_tool(query: str) -> str:
    """
    Tool that returns a text summary of top web results for a query.
    """
    results = await _duckduckgo_search(query)
    if not results:
        return "No results found."

    lines = []
    for idx, r in enumerate(results, start=1):
        lines.append(f"{idx}. {r.title} - {r.url}")
    return "\n".join(lines)

