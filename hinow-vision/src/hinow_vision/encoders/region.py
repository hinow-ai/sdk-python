"""Per-object embeddings: detect the things in a photo, then embed each one.

This is what makes clothing and product search work. A whole-image embedding of
someone wearing a jacket is dominated by the person, the pose and the
background — the jacket is a fraction of the pixels. Detecting the garment,
cropping it and embedding *that* is what puts two photos of the same jacket
next to each other.

Detection and embedding are kept separate on purpose: swap in a YOLO trained on
your own catalogue without touching the encoder, or swap in a fashion-tuned
CLIP without touching the detector.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from PIL.Image import Image as PILImage

from ..errors import EncoderUnavailable
from ..types import Detection, Region
from .base import (
    SPACE_REGION,
    ObjectDetector,
    VisualEncoder,
    crop_box,
    default_cache_dir,
    l2_normalize,
    quiet_stdout,
)

#: A starting vocabulary for clothing search. Open-vocabulary detectors take
#: these as plain text, so tune the list to your catalogue rather than
#: retraining anything.
GARMENT_LABELS = (
    "jacket",
    "coat",
    "shirt",
    "t-shirt",
    "sweater",
    "dress",
    "skirt",
    "trousers",
    "jeans",
    "shorts",
    "shoe",
    "sneaker",
    "boot",
    "bag",
    "handbag",
    "hat",
    "sunglasses",
    "watch",
)

DEFAULT_DETECTOR_MODEL = "google/owlvit-base-patch32"
#: Detections below this confidence are dropped rather than indexed as noise.
DEFAULT_MIN_DET_SCORE = 0.1


class OwlVitDetector:
    """Open-vocabulary detection: ask for "jacket" and it finds jackets.

    No retraining to add a category — the labels are just text. That
    flexibility costs inference time compared with a fixed-class YOLO, which is
    the right trade while you are still learning what your catalogue needs.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_DETECTOR_MODEL,
        *,
        min_score: float = DEFAULT_MIN_DET_SCORE,
        device: str | None = None,
        cache_dir: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.name = f"owlvit:{model_name}"
        self.min_score = min_score
        self._device = device
        self._cache_dir = cache_dir or str(default_cache_dir() / "detectors")
        self._model = None
        self._processor = None
        self._torch = None
        self._lock = threading.Lock()

    def _load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            try:
                import torch
                from transformers import OwlViTForObjectDetection, OwlViTProcessor
            except ImportError as exc:
                raise EncoderUnavailable("OWL-ViT", "region", exc) from exc

            if self._device is None:
                self._device = "cuda" if torch.cuda.is_available() else "cpu"
            with quiet_stdout():
                processor = OwlViTProcessor.from_pretrained(
                    self.model_name, cache_dir=self._cache_dir
                )
                model = OwlViTForObjectDetection.from_pretrained(
                    self.model_name, cache_dir=self._cache_dir
                )
            model.eval().to(self._device)
            self._torch = torch
            self._model = model
            self._processor = processor

    def detect(self, image: PILImage, labels: Sequence[str]) -> list[Detection]:
        """Return every box matching one of ``labels``, most confident first."""
        if not labels:
            return []
        self._load()
        torch = self._torch
        assert torch is not None and self._model is not None and self._processor is not None

        prompts = [f"a photo of a {label}" for label in labels]
        inputs = self._processor(text=[prompts], images=image, return_tensors="pt")
        inputs = {key: value.to(self._device) for key, value in inputs.items()}
        with torch.no_grad():
            outputs = self._model(**inputs)

        # OWL-ViT reports boxes in normalised coordinates; this maps them back.
        target_sizes = torch.tensor([[image.height, image.width]]).to(self._device)
        results = self._processor.post_process_grounded_object_detection(
            outputs=outputs, target_sizes=target_sizes, threshold=self.min_score
        )[0]

        detections = [
            Detection(
                bbox=tuple(float(v) for v in box.tolist()),
                label=labels[int(index)],
                score=float(score),
            )
            for box, score, index in zip(
                results["boxes"], results["scores"], results["labels"], strict=False
            )
        ]
        detections.sort(key=lambda detection: detection.score, reverse=True)
        return detections


class RegionEncoderImpl:
    """Composes a detector with a visual encoder: detect, crop, embed.

    Both halves are swappable — that is the whole point of keeping them apart.
    """

    space = SPACE_REGION

    def __init__(
        self,
        detector: ObjectDetector,
        encoder: VisualEncoder,
        *,
        labels: Sequence[str] = GARMENT_LABELS,
        max_regions: int = 8,
        pad_ratio: float = 0.06,
    ) -> None:
        self.detector = detector
        self.encoder = encoder
        self.labels = tuple(labels)
        self.max_regions = max_regions
        self.pad_ratio = pad_ratio
        self.name = f"region:{detector.name}+{encoder.name}"

    @property
    def dim(self) -> int:
        return self.encoder.dim

    def encode_regions(self, image: PILImage) -> list[Region]:
        """Detect, crop and embed each region, most confident first."""
        detections = self.detector.detect(image, self.labels)
        detections = self._deduplicate(detections)[: self.max_regions]
        if not detections:
            return []

        crops = [crop_box(image, detection.bbox, self.pad_ratio) for detection in detections]
        # One batched forward pass beats one call per crop.
        embeddings = l2_normalize(np.asarray(self.encoder.encode_batch(crops), dtype=np.float32))
        return [
            Region(
                embedding=embeddings[position],
                bbox=detection.bbox,
                label=detection.label,
                det_score=detection.score,
            )
            for position, detection in enumerate(detections)
        ]

    def _deduplicate(self, detections: Sequence[Detection], iou_threshold: float = 0.65):
        """Drop boxes that overlap one already kept.

        Open-vocabulary detectors happily return "jacket", "coat" and "shirt"
        for the same rectangle. Indexing all three triples the storage and
        makes one garment outvote the rest at query time, so the most confident
        label for a region wins and the others go.
        """
        kept: list[Detection] = []
        for detection in sorted(detections, key=lambda d: d.score, reverse=True):
            if all(_iou(detection.bbox, other.bbox) < iou_threshold for other in kept):
                kept.append(detection)
        return kept

    def __repr__(self) -> str:
        return f"<RegionEncoder {self.detector.name} + {self.encoder.name}>"


def _iou(first: Sequence[float], second: Sequence[float]) -> float:
    """Intersection over union of two boxes."""
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = inter_w * inter_h
    if intersection == 0.0:
        return 0.0
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection
    return intersection / union if union > 0 else 0.0
