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

from hinow_vision.encoders.base import (
    SPACE_FACE,
    SPACE_REGION,
    SPACE_VISUAL,
    l2_normalize,
)
from hinow_vision.types import Face, Region

#: Default background for test images; any row-0 pixel that differs is a face.
BACKGROUND = (255, 255, 255)

#: Row-1 marker colours name the kind of object; row 2 carries its appearance.
REGION_LABELS = {
    (255, 0, 0): "jacket",
    (0, 255, 0): "shoe",
    (0, 0, 255): "bag",
}


class FakeVisualEncoder:
    """Embeds an image as its 2x2 average colour: similar pictures, similar vectors."""

    space = SPACE_VISUAL
    name = "fake:visual"
    dim = 12

    #: Words the fake encoder understands, mapped to the colour they describe.
    VOCABULARY = {
        "red": (220, 40, 40),
        "blue": (40, 40, 220),
        "green": (40, 220, 40),
        "white": (255, 255, 255),
        "black": (0, 0, 0),
    }

    def encode(self, image: Image.Image) -> np.ndarray:
        thumbnail = image.convert("RGB").resize((2, 2), Image.BILINEAR)
        return l2_normalize(np.asarray(thumbnail, dtype=np.float32).ravel())

    def encode_text(self, text: str) -> np.ndarray:
        """Embed a phrase as the colour it names, into the image space.

        Real CLIP puts text and images in one space; this reproduces just
        enough of that for "a red jacket" to land near red pictures.
        """
        colour = next(
            (rgb for word, rgb in self.VOCABULARY.items() if word in text.lower()),
            (128, 128, 128),
        )
        return l2_normalize(np.asarray(list(colour) * 4, dtype=np.float32))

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


class FakeRegionEncoder:
    """Reads objects off row 1 (what it is) and row 2 (what it looks like).

    Mirrors the real encoder's composition: detection decides *what* and
    *where*, and an inner visual encoder embeds the crop. Keeping that inner
    encoder reachable is what lets a text query reach the same space, exactly
    as it does with the real CLIP-backed encoder.
    """

    space = SPACE_REGION
    name = "fake:region"
    labels = tuple(REGION_LABELS.values())

    def __init__(self, encoder=None):
        self.encoder = encoder or FakeVisualEncoder()

    @property
    def dim(self) -> int:
        return self.encoder.dim

    def encode_regions(self, image: Image.Image) -> list[Region]:
        rgb = image.convert("RGB")
        pixels = rgb.load()
        background = pixels[rgb.width - 1, rgb.height - 1]

        regions: list[Region] = []
        for x in range(min(rgb.width, 8)):
            marker = pixels[x, 1]
            if marker == background:
                continue
            size = 30.0 - x
            # Stand-in for cropping the detected box and embedding the crop.
            crop = Image.new("RGB", (4, 4), pixels[x, 2])
            regions.append(
                Region(
                    embedding=self.encoder.encode(crop),
                    bbox=(float(x), 1.0, float(x) + size, 1.0 + size),
                    label=REGION_LABELS.get(marker, "unknown"),
                    det_score=0.9,
                )
            )
        return regions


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
def region_encoder() -> FakeRegionEncoder:
    return FakeRegionEncoder()


@pytest.fixture
def make_image(tmp_path: Path):
    """Write a PNG encoding its own contents in marker pixels.

    Row 0 marks faces. Row 1 marks what each object is, row 2 what it looks
    like — so a "red jacket" and a "red shoe" can be made to embed identically
    while still being different kinds of thing.
    """

    def _make(
        name: str,
        colour: tuple[int, int, int] = BACKGROUND,
        faces: Sequence[tuple[int, int, int]] = (),
        regions: Sequence[tuple[tuple[int, int, int], tuple[int, int, int]]] = (),
        size: tuple[int, int] = (32, 32),
    ) -> Path:
        image = Image.new("RGB", size, colour)
        for x, face_colour in enumerate(faces):
            image.putpixel((x, 0), face_colour)
        for x, (label_colour, appearance) in enumerate(regions):
            image.putpixel((x, 1), label_colour)
            image.putpixel((x, 2), appearance)
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)  # PNG: lossless, so the face markers survive
        return path

    return _make


@pytest.fixture
def index(tmp_path, visual_encoder, face_encoder, region_encoder):
    from hinow_vision import ImageIndex

    with ImageIndex(
        tmp_path / "test.db",
        visual_encoder=visual_encoder,
        face_encoder=face_encoder,
        region_encoder=region_encoder,
    ) as opened:
        yield opened


@pytest.fixture
def fake_defaults(monkeypatch, visual_encoder, face_encoder, region_encoder):
    """Make the CLI (which builds its own index) use the fake encoders."""
    import hinow_vision.index as index_module

    monkeypatch.setattr(index_module, "default_visual_encoder", lambda **_: visual_encoder)
    monkeypatch.setattr(index_module, "default_face_encoder", lambda **_: face_encoder)
    monkeypatch.setattr(index_module, "default_region_encoder", lambda **_: region_encoder)
