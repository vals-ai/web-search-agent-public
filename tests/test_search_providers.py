import json
import logging
import traceback
import unittest
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from aiohttp import web
from aiohttp.test_utils import TestServer
from model_library.agent import Agent
from tavily import AsyncTavilyClient

from web_search_agent import run, search_providers
from web_search_agent import tools as agent_tools
from web_search_agent.search_providers import ProviderWebSearch, SerpApiWebSearch, format_result

SENTINEL = "SENTINEL_SERP_KEY_99"


class SearchProviderTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.requests = []
        self.response = {}
        self.status = 200
        self.serpapi_content_type = "application/json"
        self.serpapi_requests = []
        self.logger = logging.getLogger("test.search")

        async def search(request):
            self.requests.append(
                ({name.lower(): value for name, value in request.headers.items()}, await request.json())
            )
            response = {"search_id": "search_test", "session_id": "session_test", **self.response}
            return web.json_response(response, status=self.status)

        async def serpapi_search(request):
            self.serpapi_requests.append(dict(request.query))
            return web.json_response(self.response, status=self.status, content_type=self.serpapi_content_type)

        application = web.Application()
        application.router.add_post("/v1/search", search)
        application.router.add_post("/search", search)
        application.router.add_get("/search.json", serpapi_search)
        self.server = TestServer(application, access_log=None)
        await self.server.start_server()
        self.addAsyncCleanup(self.server.close)
        self.base_url = str(self.server.make_url("/"))
        self.enterContext(patch.object(search_providers, "_SERPAPI_URL", str(self.server.make_url("/search.json"))))

    async def execute_tavily(self, **options):
        with patch.dict("os.environ", {"TAVILY_API_KEY": "test-secret"}):
            client = partial(AsyncTavilyClient, api_base_url=self.base_url)
            with patch.object(agent_tools, "AsyncTavilyClient", client):
                tool = agent_tools.TavilyWebSearch(**options)
                try:
                    return await tool.execute({"search_query": "annual revenue"}, {}, self.logger)
                finally:
                    await tool._client.close()

    async def test_each_tavily_depth_reaches_the_sdk_and_preserves_results(self):
        self.response = {
            "results": [{"title": "Filing", "url": "https://example.com/filing", "content": "Revenue: $42m"}]
        }

        for depth in ("basic", "advanced", "fast", "ultra-fast"):
            with self.subTest(depth=depth):
                result = await self.execute_tavily(search_depth=depth)

                self.assertIsNone(result.error)
                self.assertIn("https://example.com/filing", result.output)
                self.assertIn("Revenue: $42m", result.output)
                headers, body = self.requests[-1]
                self.assertEqual(headers["authorization"], "Bearer test-secret")
                self.assertEqual(
                    body, {"query": "annual revenue", "search_depth": depth, "max_results": 10, "chunks_per_source": 1}
                )

    async def test_invalid_tavily_depth_fails_before_any_request(self):
        with self.assertRaisesRegex(ValueError, "depth"):
            await self.execute_tavily(search_depth="not-a-depth")

        self.assertEqual(self.requests, [])

    def serpapi_tool(self, **options) -> SerpApiWebSearch:
        with patch.dict("os.environ", {"SERPAPI_API_KEY": SENTINEL}):
            return SerpApiWebSearch(**options)

    async def test_search_index_requests_and_formats_organic_results(self):
        self.response = {
            "organic_results": [
                {"title": "Filing", "link": "https://example.com/filing", "snippet": "Revenue: $42m"},
                {"link": "https://example.com/report"},
            ],
            "related_searches": [{"link": "https://example.com/ignore"}],
        }
        result = await self.serpapi_tool().execute({"search_query": "revenue & expenses"}, {}, self.logger)

        self.assertIsNone(result.error)
        self.assertEqual(
            result.output,
            "### Filing\nhttps://example.com/filing\nRevenue: $42m\n\n### (no title)\nhttps://example.com/report\n",
        )
        self.assertEqual(
            self.serpapi_requests,
            [{"engine": "search_index", "q": "revenue & expenses", "num": "10", "api_key": SENTINEL}],
        )

    async def test_google_light_clamps_and_caps_results_even_if_upstream_returns_more(self):
        self.response = {
            "organic_results": [{"title": "No citation"}]
            + [
                {"title": f"Result {index}", "link": f"https://example.com/{index}", "snippet": "Excerpt"}
                for index in range(1, 22)
            ],
        }
        for requested, limit in ((0, 1), (2, 2), (25, 20)):
            with self.subTest(requested=requested):
                output = await self.serpapi_tool(engine="google_light", num_results=requested).search("annual revenue")
                self.assertEqual(
                    output.split("\n\n"),
                    [f"### Result {index}\nhttps://example.com/{index}\nExcerpt" for index in range(1, limit + 1)],
                )
                self.assertEqual(
                    self.serpapi_requests[-1],
                    {"engine": "google_light", "q": "annual revenue", "num": str(limit), "api_key": SENTINEL},
                )

    async def test_google_preserves_results_for_corrected_spelling(self):
        self.response = {
            "search_metadata": {"status": "Success"},
            "search_information": {"organic_results_state": "Empty showing fixed spelling results"},
            "organic_results": [{"title": "Filing", "link": "https://example.com/filing", "snippet": "Excerpt"}],
        }
        result = await self.serpapi_tool(engine="google").execute({"search_query": "anual revenu"}, {}, self.logger)

        self.assertIsNone(result.error)
        self.assertEqual(result.output, "### Filing\nhttps://example.com/filing\nExcerpt")

    async def test_successful_empty_responses_are_not_tool_errors(self):
        for details in (
            {"error": "Google hasn't returned any results for this query."},
            {"search_information": {"organic_results_state": "Fully empty"}, "error": "No organic results."},
            {"organic_results": []},
        ):
            with self.subTest(details=details):
                self.response = {"search_metadata": {"status": "Success"}, **details}
                result = await self.serpapi_tool().execute({"search_query": "unlikely query"}, {}, self.logger)
                self.assertIsNone(result.error)
                self.assertEqual(result.output, "No search results found.")

    async def test_http_and_decode_failures_do_not_expose_credentials(self):
        self.response = {"error": f"Rejected key {SENTINEL}"}
        tool = self.serpapi_tool()
        for status, content_type, message in (
            (401, "application/json", "SerpApi returned HTTP 401"),
            (200, "application/json", "SerpApi reported a search error"),
            (200, "text/plain", "Could not read the SerpApi search response"),
        ):
            with self.subTest(status=status, content_type=content_type):
                self.status = status
                self.serpapi_content_type = content_type
                with self.assertRaisesRegex(RuntimeError, message) as raised:
                    await tool.search("annual revenue")
                self.assertIsNone(raised.exception.__context__)
                self.assertNotIn(SENTINEL, "".join(traceback.format_exception(raised.exception)))
                with self.assertLogs(self.logger, level="WARNING") as logs:
                    result = await tool.execute({"search_query": "annual revenue"}, {}, self.logger)
                self.assertEqual(result.error, "serpapi search failed (RuntimeError).")
                self.assertNotIn(SENTINEL, result.output + "\n".join(logs.output))

    async def test_cli_selects_provider_and_engine_for_an_actual_search(self):
        self.response = {
            "results": [{"title": "Tavily", "url": "https://example.com/tavily", "content": "Tavily excerpt"}],
            "organic_results": [
                {"title": "SerpApi", "link": "https://example.com/serpapi", "snippet": "SerpApi excerpt"}
            ],
        }

        async def run_search(agent, _, **kwargs):
            tool = agent._tools["web_search"]
            try:
                result = await tool.execute({"search_query": "annual revenue"}, {}, self.logger)
                self.assertIsNone(result.error)
                return Mock(
                    stop_reason=Mock(value="done_tool"), final_answer=result.output, model_dump=Mock(return_value={})
                )
            finally:
                if isinstance(tool, agent_tools.TavilyWebSearch):
                    await tool._client.close()

        with (
            TemporaryDirectory() as directory,
            patch.dict("os.environ", {"TAVILY_API_KEY": "test-secret", "SERPAPI_API_KEY": SENTINEL}),
            patch("web_search_agent.agent.get_registry_model", return_value=Mock(model_name="test-model")),
            patch.object(Agent, "run", run_search),
            patch.object(agent_tools, "AsyncTavilyClient", partial(AsyncTavilyClient, api_base_url=self.base_url)),
            patch.object(run, "load_dotenv"),
        ):
            root = Path(directory)
            dataset = root / "dataset.json"
            dataset.write_text(
                json.dumps(
                    {
                        "dataset_name": "test",
                        "domain": "finance",
                        "tests": [
                            {"id": "1", "question": "Annual revenue?"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            for options, engine in (
                ([], None),
                (["--search-provider", "serpapi"], "search_index"),
                (["--search-provider", "serpapi", "--serpapi-engine", "google_light"], "google_light"),
                (["--search-provider", "serpapi", "--serpapi-engine", "google"], "google"),
            ):
                with (
                    self.subTest(options=options),
                    patch(
                        "sys.argv",
                        [
                            "web-search-agent",
                            "--dataset",
                            str(dataset),
                            "--model",
                            "test-model",
                            "--output-dir",
                            str(root),
                            "--log-dir",
                            str(root),
                            *options,
                        ],
                    ),
                ):
                    await run.main()
                    record = json.loads((root / "test" / "1.json").read_text(encoding="utf-8"))
                    self.assertEqual(record["status"], "success")
                    if engine is None:
                        self.assertEqual(self.requests[-1][1]["search_depth"], "advanced")
                        self.assertIn("https://example.com/tavily", record["answer"])
                        self.assertEqual(record["tavily_search_depth"], "advanced")
                    else:
                        self.assertEqual(self.serpapi_requests[-1]["engine"], engine)
                        self.assertIn("https://example.com/serpapi", record["answer"])
                        self.assertEqual(record["serpapi_engine"], engine)


class FakeWebSearch(ProviderWebSearch):
    def __init__(self, search) -> None:
        super().__init__("fake")
        self._search = search

    async def search(self, query: str) -> str:
        return await self._search(query, self._api_key)


class ProviderWebSearchTests(unittest.IsolatedAsyncioTestCase):
    logger = logging.getLogger("test.search")

    async def execute(self, search, args=None):
        with patch.dict("os.environ", {"FAKE_API_KEY": "test-secret"}):
            tool = FakeWebSearch(search)
        return await tool.execute({"search_query": "annual revenue"} if args is None else args, {}, self.logger)

    async def test_results_reach_the_model_with_the_query_and_key(self):
        async def search(query, api_key):
            return format_result("Filing", "https://example.com/filing", f"{query} with {len(api_key)}-char key")

        result = await self.execute(search)

        self.assertIsNone(result.error)
        self.assertEqual(result.output, "### Filing\nhttps://example.com/filing\nannual revenue with 11-char key")

    async def test_provider_errors_are_tool_errors_that_do_not_expose_keys(self):
        async def search(query, api_key):
            raise RuntimeError(f"rejected {api_key}")

        with self.assertLogs(self.logger, level="WARNING") as logs:
            result = await self.execute(search)

        self.assertEqual(result.error, "fake search failed (RuntimeError).")
        self.assertNotIn("test-secret", result.output + str(logs.output))

    async def test_result_without_url_is_an_error(self):
        async def search(query, api_key):
            return format_result("Missing URL", " ", "text")

        with self.assertLogs(self.logger, level="WARNING"):
            result = await self.execute(search)

        self.assertIsNotNone(result.error)

    async def test_empty_query_is_rejected_without_searching(self):
        async def search(query, api_key):
            raise AssertionError("searched")

        result = await self.execute(search, {"search_query": "  "})

        self.assertEqual(result.error, "Invalid search query")

    def test_missing_credentials_fail_at_construction(self):
        with patch.dict("os.environ", {"FAKE_API_KEY": ""}), self.assertRaisesRegex(ValueError, "FAKE_API_KEY"):
            FakeWebSearch(None)


if __name__ == "__main__":
    unittest.main()
