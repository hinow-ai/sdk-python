"""The index: register images, then find similar ones or identify people."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from .encoders import (
    DEFAULT_SPACES,
    SPACE_FACE,
    SPACE_REGION,
    SPACE_VISUAL,
    FaceEncoder,
    ImageSource,
    RegionEncoder,
    VisualEncoder,
    check_space,
    default_face_encoder,
    default_region_encoder,
    default_visual_encoder,
    l2_normalize,
    load_image,
    sha256_of,
)
from .errors import (
    ImageNotIndexed,
    NoFaceDetected,
    NoRegionDetected,
    TextQueryUnsupported,
)
from .store import Store
from .types import AddResult, FaceQuery, ImageRecord, Match, PersonMatch, RegionQuery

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
        path: str | Path = "hinow_vision.db",
        *,
        visual_encoder: VisualEncoder | None = None,
        face_encoder: FaceEncoder | None = None,
        region_encoder: RegionEncoder | None = None,
        face_threshold: float = DEFAULT_FACE_THRESHOLD,
    ) -> None:
        self.store = Store(path)
        self.face_threshold = face_threshold
        self._visual = visual_encoder
        self._face = face_encoder
        self._region = region_encoder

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

    @property
    def region_encoder(self) -> RegionEncoder:
        if self._region is None:
            # Share the visual encoder: the crops are embedded in the same space
            # as whole images, so one CLIP is loaded instead of two.
            self._region = default_region_encoder(encoder=self.visual_encoder)
        return self._region

    def _encoder_for(self, space: str):
        return {
            SPACE_VISUAL: lambda: self.visual_encoder,
            SPACE_FACE: lambda: self.face_encoder,
            SPACE_REGION: lambda: self.region_encoder,
        }[check_space(space)]()

    # --------------------------------------------------------------- writing

    def add(
        self,
        source: ImageSource,
        *,
        path: str | None = None,
        person: str | None = None,
        meta: dict[str, Any] | None = None,
        spaces: Sequence[str] = DEFAULT_SPACES,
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
        region_count = 0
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

        if SPACE_REGION in spaces:
            encoder = self.region_encoder
            if reindex or not self.store.has_vectors(record.id, SPACE_REGION, encoder.name):
                for region in encoder.encode_regions(image):
                    self.store.add_vector(
                        record.id,
                        SPACE_REGION,
                        encoder.name,
                        region.embedding,
                        extra={
                            "bbox": list(region.bbox),
                            "label": region.label,
                            "det_score": region.det_score,
                        },
                    )
                    region_count += 1
                touched = True

        return AddResult(
            image=record,
            visual=visual_done,
            faces=face_count,
            regions=region_count,
            skipped=not touched,
        )

    def add_paths(
        self,
        paths: Iterable[str | os.PathLike],
        *,
        person: str | None = None,
        meta: dict[str, Any] | None = None,
        spaces: Sequence[str] = DEFAULT_SPACES,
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
        spaces: Sequence[str] = DEFAULT_SPACES,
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

    def search_regions(
        self,
        source: ImageSource,
        *,
        top_k: int = 10,
        min_score: float = 0.0,
        labels: Sequence[str] | None = None,
        exclude_self: bool = True,
    ) -> list[RegionQuery]:
        """For each object detected in the query, find matching indexed objects.

        This is the clothing-search entry point: a photo of someone wearing a
        jacket comes back as one result per garment, each matched against the
        garments in the index rather than against whole photographs.

        ``labels`` restricts what a region may match to — pass ``["jacket"]``
        and a shoe in the index can never come back, however similar its
        pixels. Without it, a region matches anything.
        """
        encoder = self.region_encoder
        image = load_image(source)
        regions = encoder.encode_regions(image)
        if not regions:
            raise NoRegionDetected(
                f"nothing detected in the query image; the detector was looking for: "
                f"{', '.join(encoder.labels)}"
            )

        excluded = self._self_ids(source) if exclude_self else ()
        results: list[RegionQuery] = []
        for region in regions:
            rows = self.store.search(
                SPACE_REGION,
                encoder.name,
                region.embedding,
                top_k=top_k,
                min_score=min_score,
                exclude_image_ids=excluded,
                # Default to matching a region only against its own kind.
                labels=tuple(labels) if labels is not None else (region.label,),
            )
            results.append(RegionQuery(region=region, matches=[_row_to_match(row) for row in rows]))
        return results

    def search_text(
        self,
        text: str,
        *,
        top_k: int = 10,
        min_score: float = 0.0,
        space: str = SPACE_VISUAL,
        labels: Sequence[str] | None = None,
    ) -> list[Match]:
        """Find images by description: "a blue denim jacket".

        CLIP embeds text into the same space as images, so a phrase is just
        another query vector. Searching the ``region`` space matches the phrase
        against cropped garments instead of whole photos, which is markedly
        sharper for catalogue search.

        Text-to-image scores sit on a different scale than image-to-image ones:
        a strong text match is typically 0.2-0.35, not the 0.8+ two matching
        photographs reach. Rank text results against each other and do not
        reuse an image-to-image threshold here.
        """
        space = check_space(space)
        encoder = self._encoder_for(space)
        # Region vectors are produced by the region encoder's inner visual
        # encoder, so that is the one that has to embed the phrase.
        text_encoder = getattr(encoder, "encoder", encoder)
        if not hasattr(text_encoder, "encode_text"):
            raise TextQueryUnsupported(
                f"{getattr(text_encoder, 'name', type(text_encoder).__name__)} cannot embed text; "
                "text search needs an encoder with an encode_text method, such as ClipEncoder"
            )

        query = l2_normalize(text_encoder.encode_text(text))
        rows = self.store.search(
            space,
            encoder.name,
            query,
            top_k=top_k,
            min_score=min_score,
            labels=tuple(labels) if labels else (),
        )
        return [_row_to_match(row) for row in rows]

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

    def labels(self) -> list[tuple[str, int]]:
        """Region labels held in the index, most common first."""
        return self.store.labels()

    def stats(self) -> dict[str, Any]:
        return {
            "path": str(self.store.path),
            "images": len(self.store.images()),
            "vectors": self.store.count_vectors(),
            "visual_vectors": self.store.count_vectors(SPACE_VISUAL),
            "face_vectors": self.store.count_vectors(SPACE_FACE),
            "region_vectors": self.store.count_vectors(SPACE_REGION),
            "labels": [{"label": label, "vectors": count} for label, count in self.store.labels()],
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
        label=extra.get("label"),
        bbox=tuple(bbox) if bbox else None,
    )
