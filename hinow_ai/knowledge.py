"""
Files, vector stores and RAG — the knowledge an assistant reads from.

The API exposes the same storage twice: under ``/v1/vector_stores``, in the
OpenAI shape, and under ``/v1/rag/rags``, in the HINOW shape. ``vector_stores``
here is the OpenAI one, so code ports over unchanged; ``rag`` covers the search
endpoint that has no OpenAI equivalent.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

from ._utils import handle_error

if TYPE_CHECKING:
    from .client import Hinow


def _check(response):
    # Any 2xx is fine: creating returns 201 and accepting a job returns 202.
    if not 200 <= response.status_code < 300:
        handle_error(response)
    return response.json()


class Files:
    """Upload documents so assistants and vector stores can read them."""

    def __init__(self, client: "Hinow"):
        self._client = client

    def create(
        self,
        file: Union[bytes, Any],
        *,
        purpose: str = "assistants",
        filename: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Upload a file.

        Args:
            file: Raw ``bytes``, or any object with a ``read()`` — an open file
                works. When passing bytes, give ``filename`` so the API knows
                what to call it.
            purpose: ``assistants``, ``vision``, ``batch`` or ``fine-tune``.
            filename: Name to store it under.
        """
        if isinstance(file, bytes):
            name = filename or "upload.bin"
            payload = file
        else:
            name = filename or getattr(file, "name", "upload.bin").split("/")[-1]
            payload = file.read()

        # httpx builds the multipart body and its boundary from files= and
        # data=. The client deliberately has no default Content-Type, because
        # pinning application/json here made the API see no fields at all.
        response = self._client._client.post(
            "/v1/files",
            files={"file": (name, payload)},
            data={"purpose": purpose},
        )
        return _check(response)

    def list(self, *, purpose: Optional[str] = None, limit: Optional[int] = None) -> Dict[str, Any]:
        params = {k: v for k, v in {"purpose": purpose, "limit": limit}.items() if v is not None}
        return _check(self._client._client.get("/v1/files", params=params))

    def retrieve(self, file_id: str) -> Dict[str, Any]:
        return _check(self._client._client.get(f"/v1/files/{file_id}"))

    def content(self, file_id: str) -> bytes:
        """Raw bytes of a file you uploaded."""
        response = self._client._client.get(f"/v1/files/{file_id}/content")
        if response.status_code != 200:
            handle_error(response)
        return response.content

    def delete(self, file_id: str) -> Dict[str, Any]:
        return _check(self._client._client.delete(f"/v1/files/{file_id}"))


class VectorStoreFiles:
    def __init__(self, client: "Hinow"):
        self._client = client

    def create(
        self, vector_store_id: str, *, file_id: str, chunking_strategy: Optional[dict] = None
    ) -> Dict[str, Any]:
        """Attach an already uploaded file. Indexing happens server-side."""
        payload: Dict[str, Any] = {"file_id": file_id}
        if chunking_strategy is not None:
            payload["chunking_strategy"] = chunking_strategy
        return _check(
            self._client._client.post(f"/v1/vector_stores/{vector_store_id}/files", json=payload)
        )

    def list(self, vector_store_id: str, *, limit: Optional[int] = None) -> Dict[str, Any]:
        params = {"limit": limit} if limit is not None else {}
        return _check(
            self._client._client.get(f"/v1/vector_stores/{vector_store_id}/files", params=params)
        )

    def retrieve(self, vector_store_id: str, file_id: str) -> Dict[str, Any]:
        return _check(
            self._client._client.get(f"/v1/vector_stores/{vector_store_id}/files/{file_id}")
        )

    def delete(self, vector_store_id: str, file_id: str) -> Dict[str, Any]:
        return _check(
            self._client._client.delete(f"/v1/vector_stores/{vector_store_id}/files/{file_id}")
        )


class VectorStoreFileBatches:
    def __init__(self, client: "Hinow"):
        self._client = client

    def create(self, vector_store_id: str, *, file_ids: List[str]) -> Dict[str, Any]:
        """Attach several files in one call."""
        return _check(
            self._client._client.post(
                f"/v1/vector_stores/{vector_store_id}/file_batches", json={"file_ids": file_ids}
            )
        )

    def retrieve(self, vector_store_id: str, batch_id: str) -> Dict[str, Any]:
        return _check(
            self._client._client.get(f"/v1/vector_stores/{vector_store_id}/file_batches/{batch_id}")
        )

    def cancel(self, vector_store_id: str, batch_id: str) -> Dict[str, Any]:
        return _check(
            self._client._client.post(
                f"/v1/vector_stores/{vector_store_id}/file_batches/{batch_id}/cancel"
            )
        )


class VectorStores:
    """Searchable knowledge, in the OpenAI shape."""

    def __init__(self, client: "Hinow"):
        self._client = client
        self.files = VectorStoreFiles(client)
        self.file_batches = VectorStoreFileBatches(client)

    def create(
        self,
        *,
        name: Optional[str] = None,
        file_ids: Optional[List[str]] = None,
        metadata: Optional[dict] = None,
    ) -> Dict[str, Any]:
        payload = {
            k: v
            for k, v in {"name": name, "file_ids": file_ids, "metadata": metadata}.items()
            if v is not None
        }
        return _check(self._client._client.post("/v1/vector_stores", json=payload))

    def list(self, *, limit: Optional[int] = None) -> Dict[str, Any]:
        params = {"limit": limit} if limit is not None else {}
        return _check(self._client._client.get("/v1/vector_stores", params=params))

    def retrieve(self, vector_store_id: str) -> Dict[str, Any]:
        return _check(self._client._client.get(f"/v1/vector_stores/{vector_store_id}"))

    def update(self, vector_store_id: str, **fields) -> Dict[str, Any]:
        return _check(
            self._client._client.post(f"/v1/vector_stores/{vector_store_id}", json=fields)
        )

    def delete(self, vector_store_id: str) -> Dict[str, Any]:
        return _check(self._client._client.delete(f"/v1/vector_stores/{vector_store_id}"))


class RagDocuments:
    def __init__(self, client: "Hinow"):
        self._client = client

    def create(self, content: str, *, rag_id: Optional[str] = None, **metadata) -> Dict[str, Any]:
        """Index a piece of text directly, without uploading a file first."""
        payload: Dict[str, Any] = {"content": content}
        if rag_id is not None:
            payload["rag_id"] = rag_id
        payload.update(metadata)
        return _check(self._client._client.post("/v1/rag/documents", json=payload))

    def delete(self, document_id: str) -> Dict[str, Any]:
        return _check(self._client._client.delete(f"/v1/rag/documents/{document_id}"))


class Rag:
    """Semantic search over your own documents."""

    def __init__(self, client: "Hinow"):
        self._client = client
        self.documents = RagDocuments(client)

    def search(
        self, query: str, *, rag_id: Optional[str] = None, top_k: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Search indexed documents and return the passages that match.

        Args:
            query: What to look for.
            rag_id: Which store to search — the ``vs_...`` id from
                ``vector_stores``. Leave it out and the search runs across every
                document in the account. Note the name: the API ignores
                ``vector_store_id`` here, so passing that silently searches
                everything instead of the store you meant.
            top_k: How many passages to return.
        """
        payload: Dict[str, Any] = {"query": query}
        if rag_id is not None:
            payload["rag_id"] = rag_id
        if top_k is not None:
            payload["top_k"] = top_k
        return _check(self._client._client.post("/v1/rag/search", json=payload))

    def list(self) -> Dict[str, Any]:
        """The HINOW view of the stores. ``vector_stores.list()`` is the OpenAI one."""
        return _check(self._client._client.get("/v1/rag/rags"))

    def create(self, *, name: str, description: Optional[str] = None) -> Dict[str, Any]:
        payload = {k: v for k, v in {"name": name, "description": description}.items() if v}
        return _check(self._client._client.post("/v1/rag/rags", json=payload))

    def retrieve(self, rag_id: str) -> Dict[str, Any]:
        return _check(self._client._client.get(f"/v1/rag/rags/{rag_id}"))

    def delete(self, rag_id: str) -> Dict[str, Any]:
        return _check(self._client._client.delete(f"/v1/rag/rags/{rag_id}"))
