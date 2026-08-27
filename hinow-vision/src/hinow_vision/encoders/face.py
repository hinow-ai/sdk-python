"""Face detection and recognition embeddings from a local InsightFace model."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from PIL.Image import Image as PILImage

from ..errors import EncoderUnavailable
from ..types import Face
from .base import SPACE_FACE, default_cache_dir, l2_normalize, quiet_stdout, to_bgr

DEFAULT_MODEL = "buffalo_l"
#: Faces detected below this confidence are dropped as noise, not indexed.
DEFAULT_MIN_DET_SCORE = 0.5
#: Grey used to pad a tight crop; neutral, so it does not bias the detector.
_PAD_FILL = (128, 128, 128)


class InsightFaceEncoder:
    """Detects every face in an image and embeds it with ArcFace.

    The embedding describes the face itself, so it survives changes of clothing,
    background and lighting that would throw off a whole-image encoder. Weights
    (~330 MB for buffalo_l) download once, then it runs offline.
    """

    space = SPACE_FACE

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        det_size: tuple[int, int] = (640, 640),
        min_det_score: float = DEFAULT_MIN_DET_SCORE,
        retry_padded: bool = True,
        providers: Sequence[str] | None = None,
        cache_dir: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.name = f"insightface:{model_name}"
        self.det_size = det_size
        self.min_det_score = min_det_score
        self.retry_padded = retry_padded
        self._providers = list(providers) if providers else None
        self._cache_dir = cache_dir or str(default_cache_dir() / "insightface")
        self._app = None
        self._dim: int | None = None
        self._lock = threading.Lock()

    @property
    def dim(self) -> int:
        self._load()
        return self._dim  # type: ignore[return-value]

    def _load(self) -> None:
        if self._app is not None:
            return
        with self._lock:
            if self._app is not None:
                return
            try:
                from insightface.app import FaceAnalysis
            except ImportError as exc:
                raise EncoderUnavailable("InsightFace", "face", exc) from exc

            providers = self._providers
            if providers is None:
                try:
                    import onnxruntime

                    available = set(onnxruntime.get_available_providers())
                except ImportError as exc:
                    raise EncoderUnavailable("InsightFace", "face", exc) from exc
                # Prefer the GPU provider when the host actually has it.
                providers = [
                    p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available
                ] or ["CPUExecutionProvider"]

            with quiet_stdout():
                app = FaceAnalysis(
                    name=self.model_name,
                    root=self._cache_dir,
                    providers=providers,
                    # Landmarks, age and gender models are not needed for matching.
                    allowed_modules=["detection", "recognition"],
                )
                app.prepare(
                    ctx_id=0 if "CUDAExecutionProvider" in providers else -1,
                    det_size=self.det_size,
                )
            self._app = app
            self._dim = 512  # ArcFace embedding size for every buffalo_* pack

    def encode_faces(self, image: PILImage) -> list[Face]:
        """Return one :class:`Face` per detected face, largest first.

        Ordering by area puts the subject of a portrait ahead of bystanders, so
        callers that only want one face can take the first.
        """
        faces = self._detect(image)
        if not faces and self.retry_padded:
            # An already-cropped portrait (an ID photo, a 112x112 aligned face)
            # leaves the detector no margin to work with and comes back empty.
            # Padding manufactures that margin; bboxes are mapped back after.
            from PIL import ImageOps

            border = max(image.width, image.height)
            padded = ImageOps.expand(image, border=border, fill=_PAD_FILL)
            faces = self._detect(padded, offset=float(border))
        return faces

    def _detect(self, image: PILImage, offset: float = 0.0) -> list[Face]:
        """Run detection plus recognition, shifting bboxes back by ``offset``."""
        self._load()
        assert self._app is not None

        detections = self._app.get(to_bgr(image))
        faces: list[Face] = []
        for detection in detections:
            score = float(detection.det_score)
            if score < self.min_det_score:
                continue
            x1, y1, x2, y2 = (float(v) - offset for v in detection.bbox)
            faces.append(
                Face(
                    embedding=l2_normalize(np.asarray(detection.embedding, dtype=np.float32)),
                    bbox=(x1, y1, x2, y2),
                    det_score=score,
                )
            )
        faces.sort(key=lambda face: face.area, reverse=True)
        return faces

    def __repr__(self) -> str:
        loaded = "loaded" if self._app is not None else "lazy"
        return f"<InsightFaceEncoder {self.model_name} {loaded}>"
