"""Embeddings resource"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Union

from ._utils import handle_error

if TYPE_CHECKING:
    from .client import Hinow


@dataclass
class EmbeddingData:
    object: str
    index: int
    embedding: List[float]

    @classmethod
    def from_dict(cls, data: dict) -> "EmbeddingData":
        return cls(
            object=data.get("object", "embedding"),
            index=data.get("index", 0),
            embedding=data.get("embedding", []),
        )


@dataclass
class EmbeddingUsage:
    prompt_tokens: int
    total_tokens: int

    @classmethod
    def from_dict(cls, data: dict) -> "EmbeddingUsage":
        return cls(
            prompt_tokens=data.get("prompt_tokens", 0),
            total_tokens=data.get("total_tokens", 0),
        )


@dataclass
class EmbeddingsResponse:
    object: str
    data: List[EmbeddingData]
    model: str
    usage: EmbeddingUsage

    @classmethod
    def from_dict(cls, data: dict) -> "EmbeddingsResponse":
        return cls(
            object=data.get("object", "list"),
            data=[EmbeddingData.from_dict(d) for d in data.get("data", [])],
            model=data.get("model", ""),
            usage=EmbeddingUsage.from_dict(data.get("usage", {})),
        )


class Embeddings:
    def __init__(self, client: "Hinow"):
        self._client = client

    def create(
        self,
        *,
        model: str,
        input: Union[str, List[str]],
        encoding_format: str = "float",
        **kwargs,
    ) -> EmbeddingsResponse:
        """
        Create embeddings for text.

        Args:
            model: Model ID (e.g., "BAAI/bge-base-en-v1.5")
            input: Text string or list of strings to embed
            encoding_format: Output format ("float" or "base64")

        Returns:
            EmbeddingsResponse with embedding vectors

        Example:
            response = client.embeddings.create(
                model="BAAI/bge-base-en-v1.5",
                input=["Hello world", "Goodbye world"]
            )
            print(len(response.data[0].embedding))  # Vector dimensions
        """
        payload = {
            "model": model,
            "input": input if isinstance(input, list) else [input],
            "encoding_format": encoding_format,
        }

        payload.update(kwargs)

        response = self._client._client.post("/v1/embeddings", json=payload)

        if response.status_code != 200:
            handle_error(response)

        return EmbeddingsResponse.from_dict(response.json())

    async def create_async(
        self,
        *,
        model: str,
        input: Union[str, List[str]],
        **kwargs,
    ) -> EmbeddingsResponse:
        """Create embeddings (async)"""
        payload = {
            "model": model,
            "input": input if isinstance(input, list) else [input],
        }

        payload.update(kwargs)

        response = await self._client.async_client.post("/v1/embeddings", json=payload)

        if response.status_code != 200:
            handle_error(response)

        return EmbeddingsResponse.from_dict(response.json())
