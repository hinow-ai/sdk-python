"""The real RegionEncoder's own logic, with the detector stubbed out."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from hinow_vision.encoders.base import crop_box
from hinow_vision.encoders.region import RegionEncoderImpl, _iou
from hinow_vision.types import Detection


class StubDetector:
    """Returns fixed boxes and records the vocabulary it was asked for."""

    name = "stub"

    def __init__(self, detections):
        self._detections = list(detections)
        self.asked_for = None

    def detect(self, image, labels):
        self.asked_for = tuple(labels)
        return list(self._detections)


class RecordingEncoder:
    """Embeds each crop as its average colour, and remembers the crops."""

    name = "recording"
    dim = 3

    def __init__(self):
        self.batches = []

    def encode(self, image):
        return self.encode_batch([image])[0]

    def encode_batch(self, images):
        self.batches.append([image.size for image in images])
        return np.stack(
            [
                np.asarray(image.convert("RGB").resize((1, 1)), dtype=np.float32).ravel()
                for image in images
            ]
        )


@pytest.fixture
def image():
    return Image.new("RGB", (200, 200), (255, 255, 255))


def build(detections, **kwargs):
    detector, encoder = StubDetector(detections), RecordingEncoder()
    return RegionEncoderImpl(detector, encoder, labels=["jacket", "shoe"], **kwargs), detector


def test_each_detection_becomes_one_region(image):
    encoder, _ = build(
        [
            Detection(bbox=(0, 0, 50, 50), label="jacket", score=0.9),
            Detection(bbox=(100, 100, 150, 150), label="shoe", score=0.8),
        ]
    )

    regions = encoder.encode_regions(image)

    assert [region.label for region in regions] == ["jacket", "shoe"]
    assert [region.det_score for region in regions] == [0.9, 0.8]


def test_embeddings_are_unit_length(image):
    encoder, _ = build([Detection(bbox=(0, 0, 50, 50), label="jacket", score=0.9)])

    region = encoder.encode_regions(image)[0]

    assert np.linalg.norm(region.embedding) == pytest.approx(1.0)
    assert region.embedding.dtype == np.float32


def test_crops_are_embedded_in_one_batch(image):
    """One forward pass for every region, not one call per region."""
    encoder, _ = build(
        [
            Detection(bbox=(0, 0, 50, 50), label="jacket", score=0.9),
            Detection(bbox=(100, 100, 150, 150), label="shoe", score=0.8),
        ]
    )

    encoder.encode_regions(image)

    assert len(encoder.encoder.batches) == 1
    assert len(encoder.encoder.batches[0]) == 2


def test_the_detector_is_asked_for_the_configured_vocabulary(image):
    encoder, detector = build([])

    encoder.encode_regions(image)

    assert detector.asked_for == ("jacket", "shoe")


def test_overlapping_boxes_collapse_to_the_most_confident(image):
    """Open-vocabulary detectors label one rectangle three ways; keep one."""
    encoder, _ = build(
        [
            Detection(bbox=(0, 0, 100, 100), label="jacket", score=0.9),
            Detection(bbox=(2, 2, 98, 98), label="coat", score=0.7),
            Detection(bbox=(1, 1, 99, 99), label="shirt", score=0.5),
        ]
    )

    regions = encoder.encode_regions(image)

    assert [region.label for region in regions] == ["jacket"]


def test_distinct_objects_are_all_kept(image):
    encoder, _ = build(
        [
            Detection(bbox=(0, 0, 50, 50), label="jacket", score=0.9),
            Detection(bbox=(120, 120, 180, 180), label="shoe", score=0.7),
        ]
    )

    assert len(encoder.encode_regions(image)) == 2


def test_too_many_regions_are_capped(image):
    detections = [
        Detection(bbox=(x, 0, x + 10, 10), label="jacket", score=0.9 - x / 1000)
        for x in range(0, 200, 20)
    ]
    encoder, _ = build(detections, max_regions=3)

    assert len(encoder.encode_regions(image)) == 3


def test_an_image_with_nothing_in_it_yields_nothing(image):
    encoder, _ = build([])

    assert encoder.encode_regions(image) == []


def test_the_encoder_names_both_halves(image):
    encoder, _ = build([])

    assert encoder.name == "region:stub+recording"
    assert encoder.space == "region"
    assert encoder.dim == 3


# ------------------------------------------------------------------ helpers


def test_crop_box_pads_the_detected_rectangle():
    image = Image.new("RGB", (100, 100))

    tight = crop_box(image, (40, 40, 60, 60), pad_ratio=0.0)
    padded = crop_box(image, (40, 40, 60, 60), pad_ratio=0.5)

    assert tight.size == (20, 20)
    assert padded.size == (40, 40)  # 10px of margin on each side


def test_crop_box_stays_inside_the_image():
    image = Image.new("RGB", (100, 100))

    crop = crop_box(image, (0, 0, 100, 100), pad_ratio=0.5)

    assert crop.size == (100, 100)


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ((0, 0, 10, 10), (0, 0, 10, 10), 1.0),
        ((0, 0, 10, 10), (20, 20, 30, 30), 0.0),
        ((0, 0, 10, 10), (10, 10, 20, 20), 0.0),  # touching corners only
        ((0, 0, 10, 10), (0, 0, 5, 10), 0.5),
    ],
)
def test_iou(first, second, expected):
    assert _iou(first, second) == pytest.approx(expected)
