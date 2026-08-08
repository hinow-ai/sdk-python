"""HINOW Client"""

import os
from typing import Optional

import httpx

from ._utils import handle_error
from .chat import Chat
from .images import Images
from .audio import Audio
from .video import Video
from .embeddings import Embeddings
from .models import Models
from .tools import Tools
from .knowledge import Files, VectorStores, Rag
from .assistants import Beta


def _unwrap_balance(payload: dict) -> dict:
    if isinstance(payload, dict) and "data" in payload and "success" in payload:
        return payload["data"]
    return payload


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

        # Web search and website contact extraction.
        self.tools = Tools(self)
        # Documents and searchable knowledge.
        self.files = Files(self)
        self.vector_stores = VectorStores(self)
        self.rag = Rag(self)
        # Server-side agents, namespaced like the OpenAI SDK.
        self.beta = Beta(self)

    def _default_headers(self) -> dict:
        # No Content-Type here on purpose. httpx sets it per request:
        # application/json when you pass json=, and multipart/form-data with the
        # right boundary when you pass files=. Pinning it on the client broke
        # every upload — the API saw no fields and rejected the request.
        return {
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": "hinow-python/2.0.0",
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
        """Current account balance. Unwraps the API's ``{"data": ..., "success": ...}``."""
        response = self._client.get("/v1/balance")
        # handle_error, not raise_for_status: the caller expects the SDK's typed
        # exceptions (AuthenticationError and friends), not httpx's.
        if not 200 <= response.status_code < 300:
            handle_error(response)
        return _unwrap_balance(response.json())

    async def get_balance_async(self) -> dict:
        """Current account balance (async)."""
        response = await self.async_client.get("/v1/balance")
        if not 200 <= response.status_code < 300:
            handle_error(response)
        return _unwrap_balance(response.json())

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
