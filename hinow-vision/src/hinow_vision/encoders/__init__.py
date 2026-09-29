"""Pluggable encoders. Import the concrete ones lazily: they pull in heavy deps."""

from __future__ import annotations

from .base import (
    DEFAULT_SPACES,
    SPACE_FACE,
    SPACE_REGION,
    SPACE_VISUAL,
    SPACES,
    FaceEncoder,
    ImageSource,
    ObjectDetector,
    RegionEncoder,
    TextEncoder,
    VisualEncoder,
    check_space,
    crop_box,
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


def default_region_encoder(
    detector: ObjectDetector | None = None,
    encoder: VisualEncoder | None = None,
    **kwargs,
) -> RegionEncoder:
    """Build the stock region encoder: OWL-ViT detection into CLIP embeddings.

    Pass your own ``detector`` or ``encoder`` to swap either half — a YOLO
    trained on your catalogue, or a fashion-tuned CLIP.
    """
    from .region import OwlVitDetector, RegionEncoderImpl

    return RegionEncoderImpl(
        detector or OwlVitDetector(),
        encoder or default_visual_encoder(),
        **kwargs,
    )


__all__ = [
    "DEFAULT_SPACES",
    "SPACE_FACE",
    "SPACE_REGION",
    "SPACE_VISUAL",
    "SPACES",
    "ObjectDetector",
    "RegionEncoder",
    "TextEncoder",
    "crop_box",
    "default_region_encoder",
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
