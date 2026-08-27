"""Value objects returned by the index."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

BBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class Face:
    """A single face detected in an image, with its embedding."""

    embedding: np.ndarray
    bbox: BBox
    det_score: float

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass(frozen=True)
class Detection:
    """A region an object detector found, before it is embedded."""

    bbox: BBox
    label: str
    score: float

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass(frozen=True)
class Region:
    """One embedded part of an image — a garment, a product, an object."""

    embedding: np.ndarray
    bbox: BBox
    label: str
    det_score: float

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass(frozen=True)
class ImageRecord:
    """An image stored in the index."""

    id: int
    path: str
    sha256: str
    width: int
    height: int
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Match:
    """One indexed vector that scored against a query, with its image."""

    score: float
    image: ImageRecord
    space: str
    person: str | None = None
    label: str | None = None
    bbox: BBox | None = None

    def __repr__(self) -> str:  # keep CLI/debug output readable
        what = f" person={self.person!r}" if self.person else ""
        if self.label:
            what += f" label={self.label!r}"
        return f"<Match {self.score:.4f} {self.image.path!r}{what}>"


@dataclass(frozen=True)
class FaceQuery:
    """Results for one face found in the query image."""

    face: Face
    matches: list[Match]

    @property
    def best(self) -> Match | None:
        return self.matches[0] if self.matches else None


@dataclass(frozen=True)
class RegionQuery:
    """Results for one region detected in the query image."""

    region: Region
    matches: list[Match]

    @property
    def best(self) -> Match | None:
        return self.matches[0] if self.matches else None


@dataclass(frozen=True)
class PersonMatch:
    """An enrolled person aggregated across all of their matching faces."""

    person: str
    score: float
    matches: list[Match]

    def __repr__(self) -> str:
        return f"<PersonMatch {self.person!r} {self.score:.4f} n={len(self.matches)}>"


@dataclass(frozen=True)
class AddResult:
    """What indexing one image produced."""

    image: ImageRecord
    visual: bool = False
    faces: int = 0
    regions: int = 0
    skipped: bool = False

    def __repr__(self) -> str:
        if self.skipped:
            return f"<AddResult skipped {self.image.path!r}>"
        return (
            f"<AddResult {self.image.path!r} visual={self.visual}"
            f" faces={self.faces} regions={self.regions}>"
        )
