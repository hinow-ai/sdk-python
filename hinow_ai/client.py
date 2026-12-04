"""HINOW Client"""

import os
from typing import Optional

import httpx

from .chat import Chat
from .images import Images
from .audio import Audio
from .video import Video
from .embeddings import Embeddings
from .models import Models


class Hinow:
    """
    HINOW API Client

    Args:
        api_key: Your HINOW API key (starts with 'hi_')
        base_url: API base URL (default: https://api.hinow.ai)
        timeout: Request timeout in seconds (default: 120)
        max_retries: Maximum number of retries (default: 3)

    Example:
        client = Hinow(api_key="hi_xxx")
        response = client.chat.completions.create(
            model="google/gemma-3-27b-it",
            messages=[{"role": "user", "content": "Hello!"}]
        )
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 120.0,
        max_retries: int = 3,
    ):
        self.api_key = api_key or os.environ.get("HINOW_API_KEY")
        if not self.api_key:
            raise ValueError(
                "API key is required. Set HINOW_API_KEY environment variable or pass api_key parameter."
            )

        self.base_url = (base_url or os.environ.get("HINOW_BASE_URL", "https://api.hinow.ai")).rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries

        self._client = httpx.Client(
            base_url=self.base_url,
            headers=self._default_headers(),
            timeout=httpx.Timeout(timeout),
        )

        self._async_client: Optional[httpx.AsyncClient] = None

        # Initialize resource classes
        self.chat = Chat(self)
        self.images = Images(self)
        self.audio = Audio(self)
        self.video = Video(self)
        self.embeddings = Embeddings(self)
        self.models = Models(self)

    def _default_headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "hinow-python/0.1.0",
        }

    @property
    def async_client(self) -> httpx.AsyncClient:
        if self._async_client is None:
            self._async_client = httpx.AsyncClient(
                base_url=self.base_url,
                headers=self._default_headers(),
                timeout=httpx.Timeout(self.timeout),
            )
        return self._async_client

    def get_balance(self) -> dict:
        """Get the current balance and this month's limits (GET /v1/balance).

        Returns the raw response: ``{"success": True, "data": {...}}``. In ``data``:

        - ``balance``: credits (USD) of the account that pays. ``None`` when
          ``balance_visible`` is ``False``: a personal key used in another
          owner's organization does not see that account's balance; then
          ``month_usage`` and ``monthly_budget`` are absent too.
        - ``month_usage`` / ``monthly_budget`` (``None`` = no limit),
          ``project_usage`` / ``project_monthly_limit`` and ``reset_at`` (unix):
          only when the counters were read live.
        - ``member_monthly_limit`` (``None`` = no limit) and ``member_usage``:
          with a personal key, the person's own monthly limit and spend in the
          organization.
        """
        response = self._client.get("/v1/balance")
        response.raise_for_status()
        return response.json()

    async def get_balance_async(self) -> dict:
        """Get the current balance and this month's limits (async); see get_balance."""
        response = await self.async_client.get("/v1/balance")
        response.raise_for_status()
        return response.json()

    def close(self):
        """Close the HTTP client"""
        self._client.close()
        if self._async_client:
            # Note: async client should be closed with await
            pass

    async def aclose(self):
        """Close the async HTTP client"""
        self._client.close()
        if self._async_client:
            await self._async_client.aclose()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.aclose()
