"""
Tools — web search and website contact extraction.

Two execution models live here, and the difference matters:

- ``search()`` answers on the spot. One call, one result.
- ``website_contacts()`` starts a crawl and returns a job. The result arrives
  later, so either poll ``jobs.retrieve()`` yourself or call
  ``website_contacts_and_wait()`` and let the SDK do it.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from .exceptions import HinowError
from ._utils import handle_error

if TYPE_CHECKING:
    from .client import Hinow

SEARCH_TYPES = (
    "search",
    "images",
    "news",
    "videos",
    "places",
    "shopping",
    "scholar",
    "patents",
    "autocomplete",
)

FINISHED = ("succeeded", "failed", "cancelled")


def _raise_for_status(response) -> None:
    """
    Accept any 2xx.

    Starting a job answers 202 Accepted, not 200: the work was accepted, not
    finished. Checking for 200 exactly turned every successful crawl into an
    error.
    """
    if not 200 <= response.status_code < 300:
        handle_error(response)


def _unwrap(payload: Any) -> Any:
    """The API wraps tool payloads in ``{"data": ..., "success": true}``."""
    if isinstance(payload, dict) and "data" in payload and "success" in payload:
        return payload["data"]
    return payload


class Jobs:
    def __init__(self, client: "Hinow"):
        self._client = client

    def retrieve(self, job_id: str) -> Dict[str, Any]:
        """Current state of a job. Carries ``result`` once it succeeds."""
        response = self._client._client.get(f"/v1/tools/jobs/{job_id}")
        _raise_for_status(response)
        return _unwrap(response.json())


class Tools:
    def __init__(self, client: "Hinow"):
        self._client = client
        self.jobs = Jobs(client)

    # ------------------------------------------------------------------ #

    def search(
        self,
        query: str,
        *,
        type: str = "search",
        country: Optional[str] = None,
        lang: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Search the web. Answers immediately — there is no job to poll.

        The shape of the answer depends on ``type``:

        - ``search``, ``scholar``, ``patents`` give ``position``, ``title``,
          ``url`` and ``snippet``
        - ``news`` adds ``source`` and ``date``
        - ``places`` gives ``address``, ``phone`` and coordinates
        - ``autocomplete`` fills ``suggestions`` instead of ``results``

        Args:
            query: What to search for.
            type: One of the nine search types. Defaults to ``search``.
            country: Two-letter code that biases results, e.g. ``br``.
            lang: Language of the results, e.g. ``pt-br``.
        """
        if type not in SEARCH_TYPES:
            raise ValueError(f"invalid search type {type!r}. Valid: {', '.join(SEARCH_TYPES)}")

        payload: Dict[str, Any] = {"query": query, "type": type}
        if country is not None:
            payload["country"] = country
        if lang is not None:
            payload["lang"] = lang

        response = self._client._client.post("/v1/tools/search", json=payload)
        _raise_for_status(response)
        return _unwrap(response.json())

    # ------------------------------------------------------------------ #

    def website_contacts(
        self,
        websites: List[str],
        *,
        max_depth: Optional[int] = None,
        max_links_per_page: Optional[int] = None,
        scrape_types: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Crawl websites for emails, phone numbers and social profiles.

        Returns as soon as the crawl is accepted. Use ``jobs.retrieve()`` with
        the returned ``job_id`` to check on it, or call
        ``website_contacts_and_wait()`` to skip the bookkeeping.
        """
        payload: Dict[str, Any] = {"websites": websites}
        if max_depth is not None:
            payload["maxDepth"] = max_depth
        if max_links_per_page is not None:
            payload["maxLinksPerPage"] = max_links_per_page
        if scrape_types is not None:
            payload["scrapeTypes"] = scrape_types

        response = self._client._client.post("/v1/tools/website-contacts", json=payload)
        _raise_for_status(response)
        return _unwrap(response.json())

    def website_contacts_and_wait(
        self,
        websites: List[str],
        *,
        max_depth: Optional[int] = None,
        max_links_per_page: Optional[int] = None,
        scrape_types: Optional[List[str]] = None,
        timeout: float = 300.0,
        poll_interval: float = 3.0,
        on_poll: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """
        Crawl websites and wait for the contacts.

        Raises when the job fails, so a returned job always carries a
        ``result``.
        """
        job = self.website_contacts(
            websites,
            max_depth=max_depth,
            max_links_per_page=max_links_per_page,
            scrape_types=scrape_types,
        )
        return self.wait_for_job(
            job, timeout=timeout, poll_interval=poll_interval, on_poll=on_poll
        )

    def wait_for_job(
        self,
        job: Any,
        *,
        timeout: float = 300.0,
        poll_interval: float = 3.0,
        on_poll: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Poll a job until it stops moving. Shared by every async tool."""
        current = self.jobs.retrieve(job) if isinstance(job, str) else job
        deadline = time.monotonic() + timeout

        while current.get("status") not in FINISHED:
            if time.monotonic() >= deadline:
                raise HinowError(
                    f"Tool job {current.get('job_id')} did not finish within {timeout}s "
                    f"(status: {current.get('status')})"
                )
            time.sleep(poll_interval)
            # Note the field name: the API returns "job_id", not "id".
            current = self.jobs.retrieve(current["job_id"])
            if on_poll is not None:
                on_poll(current)

        if current.get("status") != "succeeded":
            raise HinowError(
                f"Tool job {current.get('job_id')} {current.get('status')}"
                + (f": {current['error']}" if current.get("error") else "")
            )
        return current
