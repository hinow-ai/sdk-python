"""hinow-vision — index images, then search them by look, by face, or by words.

from hinow_vision import ImageIndex

index = ImageIndex("photos.db")
index.add_dir("./catalogue")                        # register the collection
index.add("./team/ana-1.jpg", person="Ana Souza")   # register a face
index.add_dir("./products", spaces=["visual", "region"])  # register garments

index.search("./query.jpg")                # images that look alike
index.identify("./query.jpg")              # enrolled people in the photo
index.search_regions("./outfit.jpg")       # the garments, matched one by one
index.search_text("blue denim jacket")     # find by description
"""

from __future__ import annotations

from .encoders import (
    DEFAULT_SPACES,
    SPACE_FACE,
    SPACE_REGION,
    SPACE_VISUAL,
    SPACES,
    FaceEncoder,
    ObjectDetector,
    RegionEncoder,
    TextEncoder,
    VisualEncoder,
    default_face_encoder,
    default_region_encoder,
    default_visual_encoder,
)
from .errors import (
    DimensionMismatch,
    EncoderUnavailable,
    HinowVisionError,
    ImageNotIndexed,
    NoFaceDetected,
    NoRegionDetected,
    TextQueryUnsupported,
    UnknownSpace,
)
from .index import DEFAULT_FACE_THRESHOLD, IMAGE_SUFFIXES, ImageIndex
from .store import Store
from .types import (
    AddResult,
    Detection,
    Face,
    FaceQuery,
    ImageRecord,
    Match,
    PersonMatch,
    Region,
    RegionQuery,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    # index
    "ImageIndex",
    "Store",
    # values
    "AddResult",
    "Detection",
    "Face",
    "FaceQuery",
    "ImageRecord",
    "Match",
    "PersonMatch",
    "Region",
    "RegionQuery",
    # spaces and defaults
    "DEFAULT_FACE_THRESHOLD",
    "DEFAULT_SPACES",
    "IMAGE_SUFFIXES",
    "SPACE_FACE",
    "SPACE_REGION",
    "SPACE_VISUAL",
    "SPACES",
    # encoders
    "FaceEncoder",
    "ObjectDetector",
    "RegionEncoder",
    "TextEncoder",
    "VisualEncoder",
    "default_face_encoder",
    "default_region_encoder",
    "default_visual_encoder",
    # errors
    "DimensionMismatch",
    "EncoderUnavailable",
    "HinowVisionError",
    "ImageNotIndexed",
    "NoFaceDetected",
    "NoRegionDetected",
    "TextQueryUnsupported",
    "UnknownSpace",
]
