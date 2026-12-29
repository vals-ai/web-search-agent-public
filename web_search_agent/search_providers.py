import asyncio
import logging
import os
from abc import abstractmethod
from typing import Any, Literal, override

from aiohttp import ClientError, ClientSession, ClientTimeout
from model_library.agent import Tool, ToolOutput

SEARCH_TIMEOUT_SECONDS = 60
_SERPAPI_URL = "https://serpapi.com/search.json"

type SerpApiEngine = Literal["search_index", "google_light", "google"]


def format_result(title: str | None, url: str, content: str) -> str:
    if not url.strip():
        raise ValueError("Search result is missing its citation URL")

    return f"### {title or '(no title)'}\n{url}\n{content}"


class ProviderWebSearch(Tool):
    name = "web_search"
    description = (
        "Search the public internet for up-to-date information. "
        "Provide a specific search query. Results contain a title, URL, and page excerpts."
    )
    parameters: dict[str, Any] = {"search_query": {"type": "string", "description": "The specific search query to run"}}
    required: list[str] = ["search_query"]

    def __init__(self, provider: str) -> None:
        variable_name = f"{provider.upper()}_API_KEY"
        self._api_key = os.environ.get(variable_name, "").strip()
        if not self._api_key:
            raise ValueError(f"{variable_name} is required")

        self._provider = provider

    @abstractmethod
    async def search(self, query: str) -> str: ...

    @override
    async def execute(self, args: dict[str, Any], state: dict[str, Any], logger: logging.Logger) -> ToolOutput:
        query: object = args.get("search_query")
        if not isinstance(query, str) or not query.strip():
            return ToolOutput(output="A non-empty search_query is required.", error="Invalid search query")

        try:
            async with asyncio.timeout(SEARCH_TIMEOUT_SECONDS):
                return ToolOutput(output=await self.search(query))
        except Exception as error:
            # Provider bodies and exception messages can contain credentials.
            message = f"{self._provider} search failed ({type(error).__name__})."
            logger.warning(message)
            return ToolOutput(output=message, error=message)


class SerpApiWebSearch(ProviderWebSearch):
    def __init__(self, engine: SerpApiEngine = "search_index", num_results: int = 10) -> None:
        super().__init__("serpapi")
        self._engine = engine
        self._num_results = min(20, max(1, num_results))

    @override
    async def search(self, query: str) -> str:
        params = {"engine": self._engine, "q": query, "num": self._num_results, "api_key": self._api_key}
        data = None
        try:
            async with ClientSession(timeout=ClientTimeout(total=SEARCH_TIMEOUT_SECONDS)) as client:
                async with client.get(_SERPAPI_URL, params=params, allow_redirects=False) as response:
                    if response.status != 200:
                        raise RuntimeError(f"SerpApi returned HTTP {response.status}")
                    data = await response.json()
        except (ClientError, TimeoutError, ValueError):
            # Client errors can retain the request URL or body, so don't chain them.
            pass
        if not isinstance(data, dict):
            raise RuntimeError("Could not read the SerpApi search response")

        error = data.get("error")
        if error:
            status = (data.get("search_metadata") or {}).get("status")
            state = (data.get("search_information") or {}).get("organic_results_state") or ""
            if status != "Success" or not ("empty" in state.lower() or "hasn't returned any results" in error.lower()):
                raise RuntimeError("SerpApi reported a search error")

        results = []
        for result in data.get("organic_results") or ():
            link = result.get("link")
            if isinstance(link, str) and link.strip():
                results.append(format_result(result.get("title"), link, result.get("snippet") or ""))
                if len(results) == self._num_results:
                    break
        return "\n\n".join(results) or "No search results found."
