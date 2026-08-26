"""The index: register images, then find similar ones or identify people."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from .encoders import (
    SPACE_FACE,
    SPACE_VISUAL,
    SPACES,
    FaceEncoder,
    ImageSource,
    VisualEncoder,
    check_space,
    default_face_encoder,
    default_visual_encoder,
    l2_normalize,
    load_image,
    sha256_of,
)
from .errors import ImageNotIndexed, NoFaceDetected
from .store import Store
from .types import AddResult, FaceQuery, ImageRecord, Match, PersonMatch

#: File types PIL reads reliably and that people actually keep photos in.
IMAGE_SUFFIXES = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".heic", ".heif"}
)

#: Cosine similarity above which two ArcFace embeddings are treated as the same
#: person. Sane starting point for buffalo_l; tune it against your own photos.
DEFAULT_FACE_THRESHOLD = 0.35


class ImageIndex:
    """A searchable collection of images, backed by one SQLite file.

    Each image can be stored in two spaces:

    ``visual``
        one CLIP embedding of the whole picture — scene, objects, composition.
    ``face``
        one ArcFace embedding per detected face, optionally labelled with a
        person's name.

    Encoders are built on first use, so opening an index is instant and an
    index that only ever does visual search never loads the face model.
    """

    def __init__(
        self,
        path: str | Path = "imgsim.db",
        *,
        visual_encoder: VisualEncoder | None = None,
        face_encoder: FaceEncoder | None = None,
        face_threshold: float = DEFAULT_FACE_THRESHOLD,
    ) -> None:
        self.store = Store(path)
        self.face_threshold = face_threshold
        self._visual = visual_encoder
        self._face = face_encoder

    # -------------------------------------------------------------- encoders

    @property
    def visual_encoder(self) -> VisualEncoder:
        if self._visual is None:
            self._visual = default_visual_encoder()
        return self._visual

    @property
    def face_encoder(self) -> FaceEncoder:
        if self._face is None:
            self._face = default_face_encoder()
        return self._face

    def _encoder_for(self, space: str):
        return self.visual_encoder if check_space(space) == SPACE_VISUAL else self.face_encoder

    # --------------------------------------------------------------- writing

    def add(
        self,
        source: ImageSource,
        *,
        path: str | None = None,
        person: str | None = None,
        meta: dict[str, Any] | None = None,
        spaces: Sequence[str] = SPACES,
        reindex: bool = False,
    ) -> AddResult:
        """Index one image into the given spaces.

        ``path`` identifies the image and must be given for in-memory sources.
        Re-adding a known path is a no-op per space unless ``reindex`` is set,
        which makes adding a whole directory twice cheap and safe.
        """
        spaces = tuple(check_space(space) for space in spaces)
        key = _resolve_path(source, path)
        image = load_image(source)
        record = self.store.add_image(
            path=key,
            sha256=sha256_of(source),
            width=image.width,
            height=image.height,
            meta=meta,
        )

        visual_done = False
        face_count = 0
        touched = False

        if SPACE_VISUAL in spaces:
            encoder = self.visual_encoder
            if reindex or not self.store.has_vectors(record.id, SPACE_VISUAL, encoder.name):
                self.store.add_vector(record.id, SPACE_VISUAL, encoder.name, encoder.encode(image))
                visual_done = True
                touched = True

        if SPACE_FACE in spaces:
            encoder = self.face_encoder
            if reindex or not self.store.has_vectors(record.id, SPACE_FACE, encoder.name):
                for face in encoder.encode_faces(image):
                    self.store.add_vector(
                        record.id,
                        SPACE_FACE,
                        encoder.name,
                        face.embedding,
                        person=person,
                        extra={"bbox": list(face.bbox), "det_score": face.det_score},
                    )
                    face_count += 1
                touched = True
            elif person:
                # Already embedded, but now we know who it is.
                face_count = self.store.label_image_faces(record.id, person)
                touched = bool(face_count)

        return AddResult(image=record, visual=visual_done, faces=face_count, skipped=not touched)

    def add_paths(
        self,
        paths: Iterable[str | os.PathLike],
        *,
        person: str | None = None,
        meta: dict[str, Any] | None = None,
        spaces: Sequence[str] = SPACES,
        reindex: bool = False,
        on_error: str = "raise",
    ) -> list[AddResult]:
        """Index many files. ``on_error='skip'`` keeps going past bad files."""
        if on_error not in ("raise", "skip"):
            raise ValueError("on_error must be 'raise' or 'skip'")
        results: list[AddResult] = []
        for item in paths:
            try:
                results.append(
                    self.add(item, person=person, meta=meta, spaces=spaces, reindex=reindex)
                )
            except Exception:
                if on_error == "raise":
                    raise
        return results

    def add_dir(
        self,
        directory: str | os.PathLike,
        *,
        recursive: bool = True,
        person: str | None = None,
        spaces: Sequence[str] = SPACES,
        reindex: bool = False,
        on_error: str = "skip",
    ) -> list[AddResult]:
        """Index every image file under a directory."""
        root = Path(directory)
        if not root.is_dir():
            raise NotADirectoryError(f"{root} is not a directory")
        files = sorted(
            entry
            for entry in (root.rglob("*") if recursive else root.glob("*"))
            if entry.is_file() and entry.suffix.lower() in IMAGE_SUFFIXES
        )
        return self.add_paths(
            files, person=person, spaces=spaces, reindex=reindex, on_error=on_error
        )

    def label(self, path: str | os.PathLike, person: str) -> int:
        """Name the person in an already-indexed image. Returns faces labelled."""
        key = str(Path(os.fspath(path)).resolve())
        record = self.store.get_image(key)
        if record is None:
            raise ImageNotIndexed(f"{key} is not in the index")
        return self.store.label_image_faces(record.id, person)

    def remove(self, path: str | os.PathLike) -> bool:
        """Drop an image and all of its vectors. Returns whether it existed."""
        return self.store.remove_image(str(Path(os.fspath(path)).resolve()))

    # -------------------------------------------------------------- querying

    def search(
        self,
        source: ImageSource,
        *,
        top_k: int = 10,
        min_score: float = 0.0,
        exclude_self: bool = True,
    ) -> list[Match]:
        """Find images that *look* like this one (whole-image similarity)."""
        encoder = self.visual_encoder
        image = load_image(source)
        query = l2_normalize(encoder.encode(image))
        rows = self.store.search(
            SPACE_VISUAL,
            encoder.name,
            query,
            top_k=top_k,
            min_score=min_score,
            exclude_image_ids=self._self_ids(source) if exclude_self else (),
        )
        return [_row_to_match(row) for row in rows]

    def search_faces(
        self,
        source: ImageSource,
        *,
        top_k: int = 10,
        min_score: float | None = None,
        exclude_self: bool = True,
        max_faces: int | None = None,
    ) -> list[FaceQuery]:
        """For each face in the query image, find the closest indexed faces."""
        encoder = self.face_encoder
        image = load_image(source)
        faces = encoder.encode_faces(image)
        if not faces:
            raise NoFaceDetected("no face was detected in the query image")
        if max_faces is not None:
            faces = faces[:max_faces]

        threshold = self.face_threshold if min_score is None else min_score
        excluded = self._self_ids(source) if exclude_self else ()
        results: list[FaceQuery] = []
        for face in faces:
            rows = self.store.search(
                SPACE_FACE,
                encoder.name,
                face.embedding,
                top_k=top_k,
                min_score=threshold,
                exclude_image_ids=excluded,
            )
            results.append(FaceQuery(face=face, matches=[_row_to_match(row) for row in rows]))
        return results

    def identify(
        self,
        source: ImageSource,
        *,
        top_k: int = 5,
        min_score: float | None = None,
        max_faces: int | None = 1,
        exclude_self: bool = True,
    ) -> list[PersonMatch]:
        """Answer "who is this?" — enrolled people ranked by their best face.

        Only the largest face is used by default, which is what you want for a
        portrait; pass ``max_faces=None`` to consider everyone in a group shot.
        """
        encoder = self.face_encoder
        image = load_image(source)
        faces = encoder.encode_faces(image)
        if not faces:
            raise NoFaceDetected("no face was detected in the query image")
        if max_faces is not None:
            faces = faces[:max_faces]

        threshold = self.face_threshold if min_score is None else min_score
        excluded = self._self_ids(source) if exclude_self else ()

        best: dict[str, float] = {}
        grouped: dict[str, list[Match]] = {}
        for face in faces:
            rows = self.store.search(
                SPACE_FACE,
                encoder.name,
                face.embedding,
                # Enough depth that one person's many photos don't crowd out the rest.
                top_k=max(top_k * 10, 50),
                min_score=threshold,
                exclude_image_ids=excluded,
                persons_only=True,
            )
            for row in rows:
                match = _row_to_match(row)
                name = match.person
                if name is None:  # defensive: persons_only should prevent this
                    continue
                grouped.setdefault(name, []).append(match)
                best[name] = max(best.get(name, -1.0), match.score)

        people = [
            PersonMatch(
                person=name,
                score=score,
                matches=sorted(grouped[name], key=lambda m: m.score, reverse=True),
            )
            for name, score in best.items()
        ]
        people.sort(key=lambda person: person.score, reverse=True)
        return people[:top_k]

    def _self_ids(self, source: ImageSource) -> tuple[int, ...]:
        """Image ids holding the exact bytes of the query, to exclude them."""
        try:
            digest = sha256_of(source)
        except (OSError, TypeError):
            return ()
        return tuple(record.id for record in self.store.find_by_sha256(digest))

    # ------------------------------------------------------------ inspection

    def images(self) -> list[ImageRecord]:
        return self.store.images()

    def persons(self) -> list[tuple[str, int]]:
        return self.store.persons()

    def stats(self) -> dict[str, Any]:
        return {
            "path": str(self.store.path),
            "images": len(self.store.images()),
            "vectors": self.store.count_vectors(),
            "visual_vectors": self.store.count_vectors(SPACE_VISUAL),
            "face_vectors": self.store.count_vectors(SPACE_FACE),
            "persons": len(self.store.persons()),
            "encoders": [
                {"space": space, "encoder": name, "vectors": count}
                for space, name, count in self.store.encoders()
            ],
        }

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> ImageIndex:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"<ImageIndex {str(self.store.path)!r}>"


def _resolve_path(source: ImageSource, path: str | None) -> str:
    if path is not None:
        return str(Path(path).resolve()) if os.path.exists(path) else path
    if isinstance(source, (str, os.PathLike)):
        return str(Path(os.fspath(source)).resolve())
    raise ValueError("path= is required when indexing raw bytes or a PIL image")


def _row_to_match(row: dict[str, Any]) -> Match:
    extra = json.loads(row.get("extra") or "{}")
    bbox = extra.get("bbox")
    return Match(
        score=float(row["score"]),
        image=ImageRecord(
            id=int(row["image_id"]),
            path=row["path"],
            sha256=row["sha256"],
            width=int(row["width"]),
            height=int(row["height"]),
            meta=json.loads(row.get("meta") or "{}"),
        ),
        space=row["space"],
        person=row.get("person"),
        bbox=tuple(bbox) if bbox else None,
    )
