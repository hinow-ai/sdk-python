"""Models resource"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional

from ._utils import handle_error

if TYPE_CHECKING:
    from .client import Hinow


@dataclass
class ModelCost:
    value_type: str
    total: Optional[str] = None
    input: Optional[str] = None
    output: Optional[str] = None

    @classmethod
    def from_dict(cls, data: dict) -> "ModelCost":
        return cls(
            value_type=data.get("value_type", ""),
            total=data.get("total"),
            input=data.get("input"),
            output=data.get("output"),
        )


@dataclass
class Model:
    id: str
    name: str
    categories: List[str]
    popularity_score: int
    cost: Optional[ModelCost] = None
    context_window: Optional[int] = None
    max_output_tokens: Optional[int] = None

    @classmethod
    def from_dict(cls, data: dict) -> "Model":
        return cls(
            id=data.get("inputName", data.get("id", "")),
            name=data.get("name", ""),
            categories=data.get("categorys", data.get("categories", [])),
            popularity_score=data.get("popularityScore", data.get("popularity_score", 0)),
            cost=ModelCost.from_dict(data["cost"]) if data.get("cost") else None,
            context_window=data.get("context_window"),
            max_output_tokens=data.get("max_output_tokens"),
        )


@dataclass
class ModelsResponse:
    object: str
    data: List[Model]

    @classmethod
    def from_dict(cls, data: dict) -> "ModelsResponse":
        models = data.get("data", data.get("models", []))
        return cls(
            object=data.get("object", "list"),
            data=[Model.from_dict(m) for m in models],
        )


@dataclass
class Voice:
    id: str
    name: str
    language: Optional[str] = None
    gender: Optional[str] = None

    @classmethod
    def from_dict(cls, data: dict) -> "Voice":
        return cls(
            id=data.get("id", ""),
            name=data.get("name", ""),
            language=data.get("language"),
            gender=data.get("gender"),
        )


class Models:
    def __init__(self, client: "Hinow"):
        self._client = client

    def list(
        self,
        category: Optional[str] = None,
    ) -> ModelsResponse:
        """
        List available models.

        Args:
            category: Filter by category (e.g., "text_to_image")

        Returns:
            ModelsResponse with list of models

        Example:
            models = client.models.list()
            for model in models.data:
                print(f"{model.id}: {model.name}")
        """
        params = {}
        if category:
            params["category"] = category

        response = self._client._client.get("/v1/models", params=params)

        if response.status_code != 200:
            handle_error(response)

        return ModelsResponse.from_dict(response.json())

    def retrieve(self, model_id: str) -> Model:
        """
        Get details for a specific model.

        Args:
            model_id: Model identifier

        Returns:
            Model details

        Example:
            model = client.models.retrieve("google/gemma-3-27b-it")
            print(model.context_window)
        """
        response = self._client._client.get(f"/v1/models/{model_id}")

        if response.status_code != 200:
            handle_error(response)

        return Model.from_dict(response.json())

    def voices(self, model_id: str) -> List[Voice]:
        """
        Get available voices for a TTS model.

        Args:
            model_id: TTS model identifier

        Returns:
            List of available voices
        """
        response = self._client._client.get(f"/v1/models/{model_id}/voices")

        if response.status_code != 200:
            handle_error(response)

        data = response.json()
        voices = data.get("voices", data.get("data", []))
        return [Voice.from_dict(v) for v in voices]

    def languages(self, model_id: str) -> List[str]:
        """
        Get supported languages for a model.

        Args:
            model_id: Model identifier

        Returns:
            List of supported language codes
        """
        response = self._client._client.get(f"/v1/models/{model_id}/languages")

        if response.status_code != 200:
            handle_error(response)

        data = response.json()
        return data.get("languages", [])
