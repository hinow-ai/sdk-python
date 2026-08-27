"""The InsightFace wrapper's own logic, with the ONNX models stubbed out."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from hinow_vision.encoders.face import InsightFaceEncoder


class StubApp:
    """Stands in for insightface's FaceAnalysis; records what it was given."""

    def __init__(self, results):
        self._results = list(results)
        self.sizes = []

    def get(self, bgr):
        self.sizes.append((bgr.shape[1], bgr.shape[0]))
        return self._results.pop(0) if self._results else []


def detection(bbox, det_score=0.9, embedding=None):
    return SimpleNamespace(
        bbox=np.asarray(bbox, dtype=np.float32),
        det_score=det_score,
        embedding=np.asarray(embedding if embedding is not None else [3.0, 4.0], dtype=np.float32),
    )


@pytest.fixture
def encoder_factory(monkeypatch):
    def _build(results, **kwargs):
        encoder = InsightFaceEncoder(**kwargs)
        encoder._app = StubApp(results)
        encoder._dim = 512
        monkeypatch.setattr(encoder, "_load", lambda: None)
        return encoder

    return _build


@pytest.fixture
def image():
    return Image.new("RGB", (100, 100), (200, 200, 200))


def test_embeddings_come_back_unit_length(encoder_factory, image):
    encoder = encoder_factory([[detection([0, 0, 10, 10], embedding=[3.0, 4.0])]])

    face = encoder.encode_faces(image)[0]

    assert np.linalg.norm(face.embedding) == pytest.approx(1.0)
    assert face.embedding.dtype == np.float32


def test_low_confidence_detections_are_dropped(encoder_factory, image):
    encoder = encoder_factory(
        [[detection([0, 0, 10, 10], det_score=0.9), detection([0, 0, 20, 20], det_score=0.2)]],
        min_det_score=0.5,
    )

    faces = encoder.encode_faces(image)

    assert [face.det_score for face in faces] == [0.9]


def test_faces_are_sorted_largest_first(encoder_factory, image):
    encoder = encoder_factory(
        [[detection([0, 0, 10, 10]), detection([0, 0, 50, 50]), detection([0, 0, 30, 30])]]
    )

    areas = [face.area for face in encoder.encode_faces(image)]

    assert areas == sorted(areas, reverse=True)


def test_a_tight_crop_is_retried_with_padding(encoder_factory, image):
    """Nothing found at first, so the image is padded and detection re-run."""
    encoder = encoder_factory([[], [detection([100, 100, 160, 180])]])

    faces = encoder.encode_faces(image)

    assert len(faces) == 1
    # 100px image -> 100px border on each side, so the retry sees 300x300 ...
    assert encoder._app.sizes == [(100, 100), (300, 300)]
    # ... and the bbox is mapped back into the original image's coordinates.
    assert faces[0].bbox == (0.0, 0.0, 60.0, 80.0)


def test_the_retry_can_be_switched_off(encoder_factory, image):
    encoder = encoder_factory([[], [detection([100, 100, 160, 180])]], retry_padded=False)

    assert encoder.encode_faces(image) == []
    assert encoder._app.sizes == [(100, 100)]


def test_no_retry_when_the_first_pass_finds_something(encoder_factory, image):
    encoder = encoder_factory([[detection([0, 0, 10, 10])], [detection([0, 0, 90, 90])]])

    faces = encoder.encode_faces(image)

    assert len(faces) == 1
    assert encoder._app.sizes == [(100, 100)]


def test_the_wrapper_reports_which_model_it_is(encoder_factory, image):
    encoder = encoder_factory([[]], model_name="buffalo_s")

    assert encoder.name == "insightface:buffalo_s"
    assert encoder.space == "face"


def test_quiet_stdout_keeps_our_stdout_clean(capsys):
    """Model loaders print to stdout; that must not land in --json output."""
    import sys

    from hinow_vision.encoders.base import quiet_stdout

    with quiet_stdout():
        print("Applied providers: ['CPUExecutionProvider']")
    print("real output", file=sys.stdout)

    captured = capsys.readouterr()
    assert captured.out == "real output\n"
    assert "Applied providers" in captured.err
