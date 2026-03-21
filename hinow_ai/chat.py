"""Chat completions resource"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generator, List, Optional, Union

from .exceptions import APIError
from ._utils import parse_response, handle_error

if TYPE_CHECKING:
    from .client import Hinow


@dataclass
class Message:
    role: str
    content: str
    tool_calls: Optional[List[dict]] = None

    @classmethod
    def from_dict(cls, data: dict) -> "Message":
        return cls(
            role=data.get("role", ""),
            content=data.get("content", ""),
            tool_calls=data.get("tool_calls"),
        )


@dataclass
class Choice:
    index: int
    message: Message
    finish_reason: Optional[str] = None

    @classmethod
    def from_dict(cls, data: dict) -> "Choice":
        return cls(
            index=data.get("index", 0),
            message=Message.from_dict(data.get("message", {})),
            finish_reason=data.get("finish_reason"),
        )


@dataclass
class Usage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

    @classmethod
    def from_dict(cls, data: dict) -> "Usage":
        return cls(
            prompt_tokens=data.get("prompt_tokens", 0),
            completion_tokens=data.get("completion_tokens", 0),
            total_tokens=data.get("total_tokens", 0),
        )


@dataclass
class ChatCompletion:
    id: str
    object: str
    created: int
    model: str
    choices: List[Choice]
    usage: Optional[Usage] = None

    @classmethod
    def from_dict(cls, data: dict) -> "ChatCompletion":
        return cls(
            id=data.get("id", ""),
            object=data.get("object", "chat.completion"),
            created=data.get("created", 0),
            model=data.get("model", ""),
            choices=[Choice.from_dict(c) for c in data.get("choices", [])],
            usage=Usage.from_dict(data["usage"]) if data.get("usage") else None,
        )


@dataclass
class ChatCompletionChunk:
    id: str
    object: str
    created: int
    model: str
    choices: List[dict]

    @classmethod
    def from_dict(cls, data: dict) -> "ChatCompletionChunk":
        return cls(
            id=data.get("id", ""),
            object=data.get("object", "chat.completion.chunk"),
            created=data.get("created", 0),
            model=data.get("model", ""),
            choices=data.get("choices", []),
        )


class Completions:
    def __init__(self, client: "Hinow"):
        self._client = client

    def create(
        self,
        *,
        model: str,
        messages: List[dict],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        stream: bool = False,
        tools: Optional[List[dict]] = None,
        tool_choice: Optional[Union[str, dict]] = None,
        response_format: Optional[Union[dict, str]] = None,
        **kwargs,
    ) -> Union[ChatCompletion, Generator[ChatCompletionChunk, None, None]]:
        """
        Create a chat completion.

        Args:
            model: Model ID (e.g., "deepseek-ai/deepseek-v3.2")
            messages: List of messages in the conversation
            temperature: Sampling temperature (0-2)
            max_tokens: Maximum tokens to generate
            top_p: Nucleus sampling parameter
            repetition_penalty: Repetition penalty (1.0 = no penalty)
            stream: Whether to stream the response
            tools: List of tools available to the model
            tool_choice: How the model should use tools ("auto", "none", or specific)
            response_format: Response format ("text" or "json_object")

        Returns:
            ChatCompletion or Generator of ChatCompletionChunk if streaming

        Example:
            response = client.chat.completions.create(
                model="deepseek-ai/deepseek-v3.2",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "Hello!"}
                ],
                temperature=0.7,
                max_tokens=1024
            )
        """
        payload = {
            "model": model,
            "messages": messages,
        }

        if stream:
            payload["stream"] = stream

        if tools is not None:
            payload["tools"] = tools

        if tool_choice is not None:
            payload["tool_choice"] = tool_choice

        # Build parameters object (HINOW API pattern)
        parameters = {}

        if temperature is not None:
            parameters["temperature"] = str(temperature)
        if max_tokens is not None:
            parameters["max_tokens"] = str(max_tokens)
        if top_p is not None:
            parameters["top_p"] = str(top_p)
        if repetition_penalty is not None:
            parameters["repetition_penalty"] = str(repetition_penalty)
        if response_format is not None:
            if isinstance(response_format, dict) and "type" in response_format:
                parameters["response_format"] = response_format["type"]
            else:
                parameters["response_format"] = response_format

        # Add extra parameters
        for key, value in kwargs.items():
            parameters[key] = value

        if parameters:
            payload["parameters"] = parameters

        if stream:
            return self._stream(payload)

        response = self._client._client.post("/v1/chat/completions", json=payload)

        if response.status_code != 200:
            handle_error(response)

        return ChatCompletion.from_dict(response.json())

    def _stream(self, payload: dict) -> Generator[ChatCompletionChunk, None, None]:
        """Stream chat completion chunks"""
        with self._client._client.stream("POST", "/v1/chat/completions", json=payload) as response:
            if response.status_code != 200:
                handle_error(response)

            for line in response.iter_lines():
                if line.startswith("data: "):
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    try:
                        import json
                        chunk = json.loads(data)
                        yield ChatCompletionChunk.from_dict(chunk)
                    except:
                        continue

    async def create_async(
        self,
        *,
        model: str,
        messages: List[dict],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stream: bool = False,
        **kwargs,
    ) -> ChatCompletion:
        """Create a chat completion (async)"""
        payload = {
            "model": model,
            "messages": messages,
        }

        if stream:
            payload["stream"] = stream

        parameters = {}
        if temperature is not None:
            parameters["temperature"] = str(temperature)
        if max_tokens is not None:
            parameters["max_tokens"] = str(max_tokens)

        for key, value in kwargs.items():
            parameters[key] = value

        if parameters:
            payload["parameters"] = parameters

        response = await self._client.async_client.post("/v1/chat/completions", json=payload)

        if response.status_code != 200:
            handle_error(response)

        return ChatCompletion.from_dict(response.json())


class Chat:
    def __init__(self, client: "Hinow"):
        self.completions = Completions(client)
