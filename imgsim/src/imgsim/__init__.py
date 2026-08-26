"""imgsim — index images, then find similar ones or identify who is in them.

from imgsim import ImageIndex

index = ImageIndex("photos.db")
index.add_dir("./catalogue")
index.add("./team/ana-1.jpg", person="Ana Souza")

index.search("./query.jpg")      # images that look alike
index.identify("./query.jpg")    # enrolled people in the photo
"""

from __future__ import annotations

from .encoders import (
    SPACE_FACE,
    SPACE_VISUAL,
    SPACES,
    FaceEncoder,
    VisualEncoder,
    default_face_encoder,
    default_visual_encoder,
)
from .errors import (
    DimensionMismatch,
    EncoderUnavailable,
    ImageNotIndexed,
    ImgsimError,
    NoFaceDetected,
    UnknownSpace,
)
from .index import DEFAULT_FACE_THRESHOLD, IMAGE_SUFFIXES, ImageIndex
from .store import Store
from .types import AddResult, Face, FaceQuery, ImageRecord, Match, PersonMatch

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ImageIndex",
    "Store",
    "AddResult",
    "Face",
    "FaceQuery",
    "ImageRecord",
    "Match",
    "PersonMatch",
    "SPACE_FACE",
    "SPACE_VISUAL",
    "SPACES",
    "DEFAULT_FACE_THRESHOLD",
    "IMAGE_SUFFIXES",
    "FaceEncoder",
    "VisualEncoder",
    "default_face_encoder",
    "default_visual_encoder",
    "DimensionMismatch",
    "EncoderUnavailable",
    "ImageNotIndexed",
    "ImgsimError",
    "NoFaceDetected",
    "UnknownSpace",
]
