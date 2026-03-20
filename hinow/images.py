"""Images resource"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, List, Optional

from ._utils import handle_error

if TYPE_CHECKING:
    from .client import Hinow


@dataclass
class ImageData:
    url: Optional[str] = None
    b64_json: Optional[str] = None
    revised_prompt: Optional[str] = None

    @classmethod
    def from_dict(cls, data: dict) -> "ImageData":
        return cls(
            url=data.get("url"),
            b64_json=data.get("b64_json"),
            revised_prompt=data.get("revised_prompt"),
        )


@dataclass
class ImageResponse:
    created: int
    data: List[ImageData]
    model: Optional[str] = None
    provider: Optional[str] = None

    @classmethod
    def from_dict(cls, data: dict) -> "ImageResponse":
        # Handle wrapped response: { success: true, data: { urls: [...] } }
        if "data" in data and isinstance(data["data"], dict):
            inner = data["data"]
            urls = inner.get("urls", [])
            image_data = [ImageData(url=url) for url in urls]
            return cls(
                created=data.get("created", 0),
                data=image_data,
                model=inner.get("model"),
                provider=inner.get("provider"),
            )
        else:
            # Direct format: { created: ..., data: [...] }
            return cls(
                created=data.get("created", 0),
                data=[ImageData.from_dict(d) for d in data.get("data", [])],
                model=data.get("model"),
                provider=data.get("provider"),
            )


class Images:
    def __init__(self, client: "Hinow"):
        self._client = client

    def generate(
        self,
        *,
        model: str,
        prompt: str,
        n: int = 1,
        size: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        aspect_ratio: Optional[str] = None,
        output_format: Optional[str] = None,
        quality: Optional[str] = None,
        style: Optional[str] = None,
        num_inference_steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        seed: Optional[int] = None,
        **kwargs,
    ) -> ImageResponse:
        """
        Generate images from a text prompt.

        Args:
            model: Model ID (e.g., "black-forest-labs/flux-1-schnell")
            prompt: Text description of the desired image
            n: Number of images to generate
            size: Image size (e.g., "1024x1024")
            width: Image width in pixels
            height: Image height in pixels
            aspect_ratio: Aspect ratio (e.g., "1:1", "16:9")
            output_format: Output format (e.g., "jpeg", "png")
            quality: Quality setting (model-dependent)
            style: Style preset (model-dependent)
            num_inference_steps: Number of denoising steps
            guidance_scale: Classifier-free guidance scale
            seed: Random seed for reproducibility

        Returns:
            ImageResponse with generated image URLs

        Example:
            response = client.images.generate(
                model="black-forest-labs/flux-1-schnell",
                prompt="A majestic lion in the savanna",
                aspect_ratio="1:1",
                output_format="jpeg"
            )
            print(response.data[0].url)
        """
        payload = {
            "model": model,
            "prompt": prompt,
        }

        parameters = {}

        if n != 1:
            parameters["n"] = n
        if width is not None:
            parameters["width"] = width
        if height is not None:
            parameters["height"] = height
        if size is not None:
            parts = size.split("x")
            if len(parts) == 2:
                parameters["width"] = int(parts[0])
                parameters["height"] = int(parts[1])
        if aspect_ratio is not None:
            parameters["aspect_ratio"] = aspect_ratio
        if output_format is not None:
            parameters["output_format"] = output_format
        if quality is not None:
            parameters["quality"] = quality
        if style is not None:
            parameters["style"] = style
        if num_inference_steps is not None:
            parameters["num_inference_steps"] = num_inference_steps
        if guidance_scale is not None:
            parameters["guidance_scale"] = guidance_scale
        if seed is not None:
            parameters["seed"] = seed

        # Add extra parameters
        parameters.update(kwargs)

        if parameters:
            payload["parameters"] = parameters

        response = self._client._client.post("/v1/images", json=payload)

        if response.status_code != 200:
            handle_error(response)

        return ImageResponse.from_dict(response.json())

    def edit(
        self,
        *,
        model: str,
        prompt: str,
        image: Optional[str] = None,
        images: Optional[List[str]] = None,
        mask: Optional[str] = None,
        aspect_ratio: Optional[str] = None,
        output_format: Optional[str] = None,
        **kwargs,
    ) -> ImageResponse:
        """
        Edit an existing image (image-to-image).

        Args:
            model: Model ID
            prompt: Edit instructions
            image: Single image URL or base64
            images: List of image URLs or base64 strings
            mask: Optional mask image for inpainting
            aspect_ratio: Output aspect ratio
            output_format: Output format

        Returns:
            ImageResponse with edited image URLs

        Example:
            response = client.images.edit(
                model="stability-ai/sd3-turbo",
                prompt="Transform into cyberpunk style",
                images=["https://example.com/photo.jpg"]
            )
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

        if mask:
            payload["mask"] = mask

        parameters = {}

        if aspect_ratio is not None:
            parameters["aspect_ratio"] = aspect_ratio
        if output_format is not None:
            parameters["output_format"] = output_format

        parameters.update(kwargs)

        if parameters:
            payload["parameters"] = parameters

        response = self._client._client.post("/v1/images", json=payload)

        if response.status_code != 200:
            handle_error(response)

        return ImageResponse.from_dict(response.json())

    async def generate_async(
        self,
        *,
        model: str,
        prompt: str,
        **kwargs,
    ) -> ImageResponse:
        """Generate images (async)"""
        payload = {
            "model": model,
            "prompt": prompt,
        }

        if kwargs:
            payload["parameters"] = kwargs

        response = await self._client.async_client.post("/v1/images", json=payload)

        if response.status_code != 200:
            handle_error(response)

        return ImageResponse.from_dict(response.json())
