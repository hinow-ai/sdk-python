"""Whole-image embeddings from a local CLIP model (open_clip)."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from PIL.Image import Image as PILImage

from ..errors import EncoderUnavailable
from .base import SPACE_VISUAL, default_cache_dir, l2_normalize, quiet_stdout

DEFAULT_MODEL = "ViT-B-32"
DEFAULT_PRETRAINED = "laion2b_s34b_b79k"


class ClipEncoder:
    """Embeds an image as a whole: scene, objects, composition, colours.

    Weights are downloaded once (~600 MB for the default model) and then the
    encoder runs entirely offline. Everything heavy is loaded lazily, so
    constructing this object is cheap and costs nothing until the first encode.
    """

    space = SPACE_VISUAL

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        pretrained: str = DEFAULT_PRETRAINED,
        *,
        device: str | None = None,
        cache_dir: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self.name = f"clip:{model_name}/{pretrained}"
        self._device = device
        self._cache_dir = cache_dir or str(default_cache_dir() / "clip")
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._torch = None
        self._dim: int | None = None
        # Loading is guarded so concurrent first-calls don't each build a model.
        self._lock = threading.Lock()

    @property
    def device(self) -> str:
        self._load()
        return self._device  # type: ignore[return-value]

    @property
    def dim(self) -> int:
        self._load()
        return self._dim  # type: ignore[return-value]

    def _load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            try:
                import open_clip
                import torch
            except ImportError as exc:
                raise EncoderUnavailable("CLIP", "visual", exc) from exc

            if self._device is None:
                self._device = "cuda" if torch.cuda.is_available() else "cpu"

            with quiet_stdout():
                model, _, preprocess = open_clip.create_model_and_transforms(
                    self.model_name,
                    pretrained=self.pretrained,
                    cache_dir=self._cache_dir,
                )
            model.eval().to(self._device)
            self._torch = torch
            self._model = model
            self._preprocess = preprocess
            self._tokenizer = open_clip.get_tokenizer(self.model_name)
            self._dim = int(model.visual.output_dim)

    def encode(self, image: PILImage) -> np.ndarray:
        """Return one unit-length embedding for the image."""
        return self.encode_batch([image])[0]

    def encode_batch(self, images: Sequence[PILImage]) -> np.ndarray:
        """Encode several images at once; much faster than one call each."""
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        self._load()
        torch = self._torch
        assert torch is not None and self._model is not None and self._preprocess is not None

        batch = torch.stack([self._preprocess(image) for image in images]).to(self._device)
        with torch.no_grad():
            features = self._model.encode_image(batch)
        return l2_normalize(features.cpu().numpy())

    def encode_text(self, text: str) -> np.ndarray:
        """Embed a phrase into the same space as the images.

        This is what makes "blue denim jacket" a valid query against an image
        index. Note that text-to-image scores live on a different scale than
        image-to-image ones: a strong text match is typically 0.2-0.35, not the
        0.8+ you see when two photographs genuinely match. Compare text scores
        against each other, never against an image-to-image threshold.
        """
        return self.encode_texts([text])[0]

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Embed several phrases at once."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        self._load()
        torch = self._torch
        assert torch is not None and self._model is not None and self._tokenizer is not None

        tokens = self._tokenizer(list(texts)).to(self._device)
        with torch.no_grad():
            features = self._model.encode_text(tokens)
        return l2_normalize(features.cpu().numpy())

    def __repr__(self) -> str:
        loaded = "loaded" if self._model is not None else "lazy"
        return f"<ClipEncoder {self.model_name}/{self.pretrained} {loaded}>"
