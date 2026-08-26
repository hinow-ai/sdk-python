"""Encoder protocols and the shared image/vector helpers."""

from __future__ import annotations

import contextlib
import hashlib
import io
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, Union, runtime_checkable

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from PIL.Image import Image as PILImage

from ..errors import UnknownSpace
from ..types import Face

SPACE_VISUAL = "visual"
SPACE_FACE = "face"
SPACES = (SPACE_VISUAL, SPACE_FACE)

#: Anything that can be turned into an image: a path, raw bytes, or a PIL image.
ImageSource = Union[str, "os.PathLike[str]", bytes, "PILImage"]


def check_space(space: str) -> str:
    if space not in SPACES:
        raise UnknownSpace(f"unknown space {space!r}; expected one of {', '.join(SPACES)}")
    return space


@runtime_checkable
class VisualEncoder(Protocol):
    """Turns a whole image into one embedding describing how it looks."""

    space: str
    name: str
    dim: int

    def encode(self, image: PILImage) -> np.ndarray: ...

    def encode_batch(self, images: Sequence[PILImage]) -> np.ndarray: ...


@runtime_checkable
class FaceEncoder(Protocol):
    """Finds faces in an image and embeds each one."""

    space: str
    name: str
    dim: int

    def encode_faces(self, image: PILImage) -> list[Face]: ...


def l2_normalize(vector: np.ndarray, axis: int = -1) -> np.ndarray:
    """Scale vectors to unit length so cosine similarity is a plain dot product."""
    vector = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(vector, axis=axis, keepdims=True)
    # A zero vector has no direction; leave it at zero rather than dividing by zero.
    norm = np.where(norm == 0, 1.0, norm)
    return (vector / norm).astype(np.float32, copy=False)


def load_image(source: ImageSource) -> PILImage:
    """Open any supported source as an RGB PIL image."""
    from PIL import Image, ImageOps

    if isinstance(source, bytes):
        image = Image.open(io.BytesIO(source))
    elif isinstance(source, (str, os.PathLike)):
        image = Image.open(os.fspath(source))
    elif hasattr(source, "convert"):  # already a PIL image
        image = source
    else:
        raise TypeError(f"cannot load an image from {type(source).__name__}")

    # Phone photos carry rotation in EXIF; bake it in so the pixels match what a human sees.
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def image_bytes(source: ImageSource) -> bytes:
    """Read the raw bytes behind a source, for hashing."""
    if isinstance(source, bytes):
        return source
    if isinstance(source, (str, os.PathLike)):
        return Path(os.fspath(source)).read_bytes()
    buffer = io.BytesIO()
    source.save(buffer, format="PNG")
    return buffer.getvalue()


def sha256_of(source: ImageSource) -> str:
    return hashlib.sha256(image_bytes(source)).hexdigest()


def to_bgr(image: PILImage) -> np.ndarray:
    """PIL is RGB; OpenCV-based models (InsightFace) expect BGR."""
    return np.asarray(image, dtype=np.uint8)[:, :, ::-1].copy()


@contextlib.contextmanager
def quiet_stdout():
    """Send anything printed to stdout to stderr instead.

    Model loaders chatter on stdout ("Applied providers: ...", download
    progress). That is fine on a terminal but corrupts ``imgsim --json`` and
    anything else piping our stdout, so it is diverted while models load.
    """
    with contextlib.redirect_stdout(sys.stderr):
        yield


def default_cache_dir() -> Path:
    """Where downloaded model weights live, honouring IMGSIM_CACHE_DIR."""
    override = os.environ.get("IMGSIM_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "imgsim"


__all__ = [
    "SPACE_VISUAL",
    "SPACE_FACE",
    "SPACES",
    "ImageSource",
    "VisualEncoder",
    "FaceEncoder",
    "check_space",
    "l2_normalize",
    "load_image",
    "image_bytes",
    "sha256_of",
    "to_bgr",
    "default_cache_dir",
    "quiet_stdout",
]
