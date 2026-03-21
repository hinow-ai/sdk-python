"""Video resource"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional

from ._utils import handle_error

if TYPE_CHECKING:
    from .client import Hinow


@dataclass
class VideoData:
    url: str
    thumbnail_url: Optional[str] = None
    duration: Optional[float] = None

    @classmethod
    def from_dict(cls, data: dict) -> "VideoData":
        return cls(
            url=data.get("url", ""),
            thumbnail_url=data.get("thumbnail_url"),
            duration=data.get("duration"),
        )


@dataclass
class VideoResponse:
    data: List[VideoData]
    model: Optional[str] = None
    provider: Optional[str] = None

    @classmethod
    def from_dict(cls, data: dict) -> "VideoResponse":
        inner = data.get("data", data)
        urls = inner.get("urls", [])
        video_data = [VideoData(url=url) for url in urls]
        return cls(
            data=video_data,
            model=inner.get("model"),
            provider=inner.get("provider"),
        )


class Video:
    def __init__(self, client: "Hinow"):
        self._client = client

    def generate(
        self,
        *,
        model: str,
        prompt: str,
        image: Optional[str] = None,
        images: Optional[List[str]] = None,
        duration: Optional[float] = None,
        fps: Optional[int] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        aspect_ratio: Optional[str] = None,
        output_format: Optional[str] = None,
        seed: Optional[int] = None,
        **kwargs,
    ) -> VideoResponse:
        """
        Generate a video from text or image.

        Args:
            model: Model ID (e.g., "runway/gen-3-alpha")
            prompt: Text description
            image: Single starting image (URL or base64)
            images: List of images
            duration: Video duration in seconds
            fps: Frames per second
            width: Video width
            height: Video height
            aspect_ratio: Aspect ratio (e.g., "16:9")
            output_format: Output format (e.g., "mp4")
            seed: Random seed

        Returns:
            VideoResponse with video URLs

        Example:
            response = client.video.generate(
                model="runway/gen-3-alpha",
                prompt="A rocket launching into space",
                aspect_ratio="16:9"
            )
            print(response.data[0].url)
        """
        payload = {
            "model": model,
            "prompt": prompt,
        }

        # Support both single image and array
        if images:
            payload["images"] = images
        elif image:
            payload["images"] = [image]

        parameters = {}

        if duration is not None:
            parameters["duration"] = duration
        if fps is not None:
            parameters["fps"] = fps
        if width is not None:
            parameters["width"] = width
        if height is not None:
            parameters["height"] = height
        if aspect_ratio is not None:
            parameters["aspect_ratio"] = aspect_ratio
        if output_format is not None:
            parameters["output_format"] = output_format
        if seed is not None:
            parameters["seed"] = seed

        parameters.update(kwargs)

        if parameters:
            payload["parameters"] = parameters

        response = self._client._client.post("/v1/videos", json=payload)

        if response.status_code != 200:
            handle_error(response)

        return VideoResponse.from_dict(response.json())

    async def generate_async(
        self,
        *,
        model: str,
        prompt: str,
        **kwargs,
    ) -> VideoResponse:
        """Generate video (async)"""
        payload = {
            "model": model,
            "prompt": prompt,
        }

        if kwargs:
            payload["parameters"] = kwargs

        response = await self._client.async_client.post("/v1/videos", json=payload)

        if response.status_code != 200:
            handle_error(response)

        return VideoResponse.from_dict(response.json())
