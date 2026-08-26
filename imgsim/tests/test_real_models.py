"""End-to-end checks against the real models.

Skipped by default: they download several hundred megabytes of weights on first
run. Enable with ``IMGSIM_REAL_MODELS=1 pytest``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from PIL import Image, ImageEnhance

from imgsim import ImageIndex

pytestmark = pytest.mark.skipif(
    os.environ.get("IMGSIM_REAL_MODELS") != "1",
    reason="set IMGSIM_REAL_MODELS=1 to run against the real models",
)


def sample_dir() -> Path:
    insightface = pytest.importorskip("insightface")
    return Path(insightface.__file__).parent / "data" / "images"


@pytest.fixture
def face_index(tmp_path):
    from imgsim.encoders.face import InsightFaceEncoder

    with ImageIndex(tmp_path / "real.db", face_encoder=InsightFaceEncoder()) as index:
        yield index


def _degrade(image: Image.Image, path: Path) -> Path:
    """Make a plausibly different photo: smaller, rotated, dim, re-compressed."""
    out = image.resize((max(64, image.width // 2), max(64, image.height // 2)), Image.LANCZOS)
    out = out.rotate(9, expand=True, fillcolor=(128, 128, 128))
    out = ImageEnhance.Brightness(out).enhance(0.7)
    out.save(path, quality=55)
    return path


def test_the_same_person_scores_far_above_a_stranger(face_index, tmp_path):
    samples = sample_dir()
    group = Image.open(samples / "t1.jpg").convert("RGB")
    faces = face_index.face_encoder.encode_faces(group)
    assert len(faces) >= 2, "the sample group photo should contain several faces"

    def crop(face):
        x1, y1, x2, y2 = face.bbox
        pad = (x2 - x1) * 0.8
        return group.crop(
            (
                max(0, x1 - pad),
                max(0, y1 - pad),
                min(group.width, x2 + pad),
                min(group.height, y2 + pad),
            )
        )

    a, b = crop(faces[0]), crop(faces[1])
    a.save(tmp_path / "a.jpg", quality=95)
    b.save(tmp_path / "b.jpg", quality=95)
    face_index.add(tmp_path / "a.jpg", person="Person A", spaces=["face"])
    face_index.add(tmp_path / "b.jpg", person="Person B", spaces=["face"])

    people = face_index.identify(_degrade(a, tmp_path / "a-again.jpg"), min_score=-1.0, top_k=5)
    scores = {person.person: person.score for person in people}

    assert scores["Person A"] > 0.6
    assert scores["Person B"] < 0.3
    assert people[0].person == "Person A"


def test_a_tightly_cropped_portrait_is_still_detected(face_index):
    """ID-style crops leave no margin; the padded retry rescues them."""
    from imgsim.encoders.face import InsightFaceEncoder

    tight = Image.open(sample_dir() / "Tom_Hanks_54745.png").convert("RGB")

    assert InsightFaceEncoder(retry_padded=False).encode_faces(tight) == []
    assert len(InsightFaceEncoder(retry_padded=True).encode_faces(tight)) == 1


def test_clip_returns_unit_length_vectors(tmp_path):
    import numpy as np

    from imgsim.encoders.clip import ClipEncoder

    encoder = ClipEncoder()
    images = [Image.open(path).convert("RGB") for path in sorted(sample_dir().glob("*"))]

    batch = encoder.encode_batch(images)

    assert batch.shape == (len(images), encoder.dim)
    assert batch.dtype == np.float32
    assert np.allclose(np.linalg.norm(batch, axis=1), 1.0, atol=1e-5)
    assert np.allclose(encoder.encode(images[0]), batch[0], atol=1e-5)
