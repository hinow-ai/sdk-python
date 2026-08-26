"""Pluggable encoders. Import the concrete ones lazily: they pull in heavy deps."""

from __future__ import annotations

from .base import (
    SPACE_FACE,
    SPACE_VISUAL,
    SPACES,
    FaceEncoder,
    ImageSource,
    VisualEncoder,
    check_space,
    default_cache_dir,
    image_bytes,
    l2_normalize,
    load_image,
    sha256_of,
    to_bgr,
)


def default_visual_encoder(**kwargs) -> VisualEncoder:
    """Build the stock whole-image encoder (CLIP ViT-B/32)."""
    from .clip import ClipEncoder

    return ClipEncoder(**kwargs)


def default_face_encoder(**kwargs) -> FaceEncoder:
    """Build the stock face encoder (InsightFace buffalo_l / ArcFace)."""
    from .face import InsightFaceEncoder

    return InsightFaceEncoder(**kwargs)


__all__ = [
    "SPACE_FACE",
    "SPACE_VISUAL",
    "SPACES",
    "FaceEncoder",
    "ImageSource",
    "VisualEncoder",
    "check_space",
    "default_cache_dir",
    "default_face_encoder",
    "default_visual_encoder",
    "image_bytes",
    "l2_normalize",
    "load_image",
    "sha256_of",
    "to_bgr",
]
