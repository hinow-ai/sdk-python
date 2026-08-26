"""Exceptions raised by imgsim."""

from __future__ import annotations


class ImgsimError(Exception):
    """Base class for every error raised by imgsim."""


class EncoderUnavailable(ImgsimError):
    """An encoder was requested but its optional dependencies are missing."""

    def __init__(self, encoder: str, extra: str, cause: BaseException | None = None) -> None:
        message = (
            f"the {encoder} encoder needs extra dependencies that are not installed. "
            f"Install them with: pip install 'imgsim[{extra}]'"
        )
        if cause is not None:
            message += f" (import failed: {cause})"
        super().__init__(message)
        self.encoder = encoder
        self.extra = extra


class NoFaceDetected(ImgsimError):
    """A face-space operation ran on an image with no detectable face."""


class DimensionMismatch(ImgsimError):
    """A vector was written to a space that stores vectors of a different size."""


class UnknownSpace(ImgsimError):
    """A space other than 'visual' or 'face' was requested."""


class ImageNotIndexed(ImgsimError):
    """An operation referenced an image that is not in the index."""
