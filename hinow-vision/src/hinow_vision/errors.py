"""Exceptions raised by hinow-vision."""

from __future__ import annotations


class HinowVisionError(Exception):
    """Base class for every error raised by hinow-vision."""


class EncoderUnavailable(HinowVisionError):
    """An encoder was requested but its optional dependencies are missing."""

    def __init__(self, encoder: str, extra: str, cause: BaseException | None = None) -> None:
        message = (
            f"the {encoder} encoder needs extra dependencies that are not installed. "
            f"Install them with: pip install 'hinow-vision[{extra}]'"
        )
        if cause is not None:
            message += f" (import failed: {cause})"
        super().__init__(message)
        self.encoder = encoder
        self.extra = extra


class NoFaceDetected(HinowVisionError):
    """A face-space operation ran on an image with no detectable face."""


class NoRegionDetected(HinowVisionError):
    """A region-space operation ran on an image where the detector found nothing."""


class TextQueryUnsupported(HinowVisionError):
    """A text query was issued against an encoder that cannot embed text."""


class DimensionMismatch(HinowVisionError):
    """A vector was written to a space that stores vectors of a different size."""


class UnknownSpace(HinowVisionError):
    """A space other than 'visual' or 'face' was requested."""


class ImageNotIndexed(HinowVisionError):
    """An operation referenced an image that is not in the index."""
