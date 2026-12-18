"""A small client for the Yew Search HTTP API.

Only what the integration needs: read the user's default configs, list
summary and agent configs, create a search, and stream its answer.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
import json
import re
from typing import Any

import aiohttp

from .const import ANSWER_TIMEOUT, MODE_SUMMARY, REQUEST_TIMEOUT


class YewSearchError(Exception):
    """Any error talking to Yew Search."""


class YewSearchConnectionError(YewSearchError):
    """Yew Search could not be reached."""


class YewSearchAuthError(YewSearchError):
    """The API key was rejected."""


class YewSearchClient:
    """Talks to one Yew Search backend with one API key."""

    def __init__(self, session: aiohttp.ClientSession, url: str, api_key: str) -> None:
        """Initialize the client."""
        self._session = session
        self._url = url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {api_key}"}

    async def _request(
        self, method: str, path: str, json_body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        try:
            async with self._session.request(
                method,
                f"{self._url}{path}",
                headers=self._headers,
                json=json_body,
                timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT),
            ) as response:
                if response.status == 401:
                    raise YewSearchAuthError("The API key was rejected")
                if response.status >= 400:
                    raise YewSearchError(
                        f"{method} {path} failed with HTTP {response.status}: "
                        f"{await response.text()}"
                    )
                return await response.json()
        except (aiohttp.ClientError, TimeoutError) as err:
            raise YewSearchConnectionError(str(err)) from err

    async def async_get_user_setting(self) -> dict[str, Any]:
        """Return the API key owner's settings, including default config ids."""
        return (await self._request("GET", "/v1/user-setting"))["result"]

    async def async_list_configs(self, mode: str) -> list[dict[str, Any]]:
        """Return the summary or agent configs the API key owner can use."""
        path = "/v1/rag-config" if mode == MODE_SUMMARY else "/v1/agent-config"
        return (await self._request("GET", f"{path}?limit=100"))["results"]

    async def async_create_search(self, body: dict[str, Any]) -> str:
        """Save a search and return its id. It runs when its answer is read."""
        response = await self._request("POST", "/v1/search-query", body)
        return response["result"]["id"]

    async def async_stream_answer(
        self, mode: str, search_query_id: str
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield the server-sent events of a search's summary or agent answer."""
        path = "/v1/search/rag" if mode == MODE_SUMMARY else "/v1/search/agent"
        try:
            async with self._session.get(
                f"{self._url}{path}",
                params={"searchQueryId": search_query_id},
                headers={**self._headers, "Accept": "text/event-stream"},
                timeout=aiohttp.ClientTimeout(
                    total=ANSWER_TIMEOUT, sock_connect=REQUEST_TIMEOUT
                ),
            ) as response:
                if response.status == 401:
                    raise YewSearchAuthError("The API key was rejected")
                if response.status >= 400:
                    raise YewSearchError(
                        f"GET {path} failed with HTTP {response.status}: "
                        f"{await response.text()}"
                    )
                buffer = ""
                async for raw in response.content.iter_any():
                    buffer += raw.decode("utf-8", errors="replace")
                    while "\n\n" in buffer:
                        event, buffer = buffer.split("\n\n", 1)
                        if (parsed := _parse_event(event)) is not None:
                            yield parsed
                if (parsed := _parse_event(buffer)) is not None:
                    yield parsed
        except (aiohttp.ClientError, TimeoutError) as err:
            raise YewSearchConnectionError(str(err)) from err


def _parse_event(raw: str) -> dict[str, Any] | None:
    """Parse one SSE event's data line as JSON, skipping keep-alives."""
    data = "\n".join(
        line[len("data:") :].strip()
        for line in raw.splitlines()
        if line.startswith("data:")
    )
    if not data:
        return None
    try:
        parsed = json.loads(data)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


# A citation like [2] or [1, 3], with the space before it.
_CITATION = re.compile(r"\s?\[\d+(?:\s*,\s*\d+)*\]")
# The end of a chunk that could still become a citation in the next chunk.
_PARTIAL_CITATION = re.compile(r"\s?\[[\d,\s]*$")


class CitationStripper:
    """Remove citation markers like [2] from streamed text.

    Summaries cite their sources by number, which reads badly aloud. A marker
    can be split across chunks, so a possible start of one is held back until
    the next chunk shows whether it is a citation.
    """

    def __init__(self) -> None:
        """Initialize the stripper."""
        self._pending = ""

    def feed(self, text: str) -> str:
        """Return the text that is safe to emit now."""
        text = _CITATION.sub("", self._pending + text)
        if (match := _PARTIAL_CITATION.search(text)) is not None:
            self._pending = text[match.start() :]
            return text[: match.start()]
        self._pending = ""
        return text

    def flush(self) -> str:
        """Return whatever was held back, at the end of the stream."""
        text, self._pending = self._pending, ""
        return text
