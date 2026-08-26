"""Fake encoders so the test suite runs in a second, with no model downloads.

They keep the real contracts — unit-length float32 vectors, faces sorted by
area — so everything above them (store, index, CLI) is exercised for real.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from imgsim.encoders.base import SPACE_FACE, SPACE_VISUAL, l2_normalize
from imgsim.types import Face

#: Default background for test images; any row-0 pixel that differs is a face.
BACKGROUND = (255, 255, 255)


class FakeVisualEncoder:
    """Embeds an image as its 2x2 average colour: similar pictures, similar vectors."""

    space = SPACE_VISUAL
    name = "fake:visual"
    dim = 12

    def encode(self, image: Image.Image) -> np.ndarray:
        thumbnail = image.convert("RGB").resize((2, 2), Image.BILINEAR)
        return l2_normalize(np.asarray(thumbnail, dtype=np.float32).ravel())

    def encode_batch(self, images: Sequence[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self.encode(image) for image in images])


class FakeFaceEncoder:
    """Treats each non-white pixel in row 0 as a face; its colour is the identity."""

    space = SPACE_FACE
    name = "fake:face"
    dim = 16

    def encode_faces(self, image: Image.Image) -> list[Face]:
        rgb = image.convert("RGB")
        pixels = rgb.load()
        # The bottom-right corner is never a marker, so it is the background.
        background = pixels[rgb.width - 1, rgb.height - 1]
        # Two photos of one person differ slightly; drive that from the background.
        jitter = int(np.asarray(rgb, dtype=np.float32).mean() * 1000)

        faces: list[Face] = []
        for x in range(min(rgb.width, 8)):
            colour = pixels[x, 0]
            if colour == background:
                continue
            size = 40.0 - x  # first marker is the biggest face
            faces.append(
                Face(
                    embedding=_identity_vector(colour, jitter, self.dim),
                    bbox=(float(x), 0.0, float(x) + size, size),
                    det_score=0.99,
                )
            )
        faces.sort(key=lambda face: face.area, reverse=True)
        return faces


def _identity_vector(colour: tuple[int, int, int], jitter: int, dim: int) -> np.ndarray:
    seed = colour[0] * 65536 + colour[1] * 256 + colour[2]
    base = np.random.default_rng(seed).standard_normal(dim).astype(np.float32)
    # Small, deterministic wobble: same person across photos stays well above
    # the threshold, different people stay far below it.
    noise = np.random.default_rng(jitter).standard_normal(dim).astype(np.float32)
    return l2_normalize(base + 0.03 * noise)


@pytest.fixture
def visual_encoder() -> FakeVisualEncoder:
    return FakeVisualEncoder()


@pytest.fixture
def face_encoder() -> FakeFaceEncoder:
    return FakeFaceEncoder()


@pytest.fixture
def make_image(tmp_path: Path):
    """Write a PNG whose background is `colour` and whose row 0 marks faces."""

    def _make(
        name: str,
        colour: tuple[int, int, int] = BACKGROUND,
        faces: Sequence[tuple[int, int, int]] = (),
        size: tuple[int, int] = (32, 32),
    ) -> Path:
        image = Image.new("RGB", size, colour)
        for x, face_colour in enumerate(faces):
            image.putpixel((x, 0), face_colour)
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)  # PNG: lossless, so the face markers survive
        return path

    return _make


@pytest.fixture
def index(tmp_path, visual_encoder, face_encoder):
    from imgsim import ImageIndex

    with ImageIndex(
        tmp_path / "test.db", visual_encoder=visual_encoder, face_encoder=face_encoder
    ) as opened:
        yield opened


@pytest.fixture
def fake_defaults(monkeypatch, visual_encoder, face_encoder):
    """Make the CLI (which builds its own index) use the fake encoders."""
    import imgsim.index as index_module

    monkeypatch.setattr(index_module, "default_visual_encoder", lambda **_: visual_encoder)
    monkeypatch.setattr(index_module, "default_face_encoder", lambda **_: face_encoder)
