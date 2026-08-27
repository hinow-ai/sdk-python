"""Optional HTTP API: POST an image, get similar images, people or garments back.

Run it with::

    pip install 'hinow-vision[server]'
    python -m hinow_vision.server --db photos.db --port 8000

Endpoints:

``POST /images``       multipart ``file`` (+ optional ``person``, ``spaces``)
``POST /search``       multipart ``file`` -> visually similar images
``POST /identify``     multipart ``file`` -> enrolled people in the photo
``POST /regions``      multipart ``file`` -> each garment/object, matched
``GET  /search-text``  ``?q=blue+denim+jacket`` -> images matching a description
``GET  /persons``      who is enrolled
``GET  /labels``       which region labels are indexed
``GET  /stats``        what the index holds
"""

from __future__ import annotations

import argparse
from typing import Any, Optional

from .errors import (
    HinowVisionError,
    NoFaceDetected,
    NoRegionDetected,
    TextQueryUnsupported,
)
from .index import ImageIndex
from .types import Match

# FastAPI has to be imported at module scope, not inside create_app: this module
# uses postponed annotations, so pydantic resolves every endpoint's types by name
# against these globals. Names that only exist as function locals never resolve.
try:
    from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile

    _IMPORT_ERROR: Optional[ImportError] = None
except ImportError as exc:  # pragma: no cover - depends on the extra
    _IMPORT_ERROR = exc


def _match_payload(match: Match) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "score": round(match.score, 4),
        "path": match.image.path,
        "space": match.space,
        "meta": match.image.meta,
    }
    if match.person:
        payload["person"] = match.person
    if match.label:
        payload["label"] = match.label
    if match.bbox:
        payload["bbox"] = [round(value, 1) for value in match.bbox]
    return payload


def _split_spaces(spaces: Optional[str]) -> dict[str, Any]:
    """Turn a "visual,region" form field into an add() keyword argument."""
    if not spaces:
        return {}
    return {"spaces": [space.strip() for space in spaces.split(",") if space.strip()]}


def create_app(index: ImageIndex) -> FastAPI:
    """Build a FastAPI app serving an already-open index."""
    if _IMPORT_ERROR is not None:  # pragma: no cover - depends on the extra
        raise HinowVisionError(
            "the HTTP server needs extra dependencies. Install them with: "
            "pip install 'hinow-vision[server]'"
        ) from _IMPORT_ERROR

    app = FastAPI(
        title="hinow-vision",
        description="Image similarity, face recognition and per-object search.",
    )

    @app.get("/stats")
    def stats() -> dict[str, Any]:
        return index.stats()

    @app.get("/persons")
    def persons() -> list[dict[str, Any]]:
        return [{"person": name, "faces": count} for name, count in index.persons()]

    @app.get("/labels")
    def labels() -> list[dict[str, Any]]:
        return [{"label": name, "vectors": count} for name, count in index.labels()]

    @app.post("/images")
    async def add_image(
        file: UploadFile = File(...),
        person: Optional[str] = Form(default=None),
        path: Optional[str] = Form(default=None),
        spaces: Optional[str] = Form(default=None),
    ) -> dict[str, Any]:
        payload = await file.read()
        key = path or file.filename
        if not key:
            raise HTTPException(400, "the upload needs a filename, or an explicit path field")
        try:
            result = index.add(payload, path=key, person=person, **_split_spaces(spaces))
        except HinowVisionError as error:
            raise HTTPException(400, str(error)) from error
        return {
            "path": result.image.path,
            "visual": result.visual,
            "faces": result.faces,
            "regions": result.regions,
            "skipped": result.skipped,
        }

    @app.post("/search")
    async def search(
        file: UploadFile = File(...),
        top_k: int = Query(default=10, ge=1, le=200),
        min_score: float = Query(default=0.0, ge=-1.0, le=1.0),
    ) -> dict[str, Any]:
        payload = await file.read()
        try:
            matches = index.search(payload, top_k=top_k, min_score=min_score)
        except HinowVisionError as error:
            raise HTTPException(400, str(error)) from error
        return {"matches": [_match_payload(match) for match in matches]}

    @app.post("/identify")
    async def identify(
        file: UploadFile = File(...),
        top_k: int = Query(default=5, ge=1, le=100),
        min_score: Optional[float] = Query(default=None, ge=-1.0, le=1.0),
        all_faces: bool = Query(default=False),
    ) -> dict[str, Any]:
        payload = await file.read()
        try:
            people = index.identify(
                payload,
                top_k=top_k,
                min_score=min_score,
                max_faces=None if all_faces else 1,
            )
        except NoFaceDetected as error:
            raise HTTPException(422, str(error)) from error
        except HinowVisionError as error:
            raise HTTPException(400, str(error)) from error
        return {
            "people": [
                {
                    "person": person.person,
                    "score": round(person.score, 4),
                    "matches": [_match_payload(match) for match in person.matches],
                }
                for person in people
            ]
        }

    @app.post("/regions")
    async def regions(
        file: UploadFile = File(...),
        top_k: int = Query(default=10, ge=1, le=200),
        min_score: float = Query(default=0.0, ge=-1.0, le=1.0),
        label: Optional[list[str]] = Query(default=None),
    ) -> dict[str, Any]:
        payload = await file.read()
        try:
            queries = index.search_regions(payload, top_k=top_k, min_score=min_score, labels=label)
        except NoRegionDetected as error:
            raise HTTPException(422, str(error)) from error
        except HinowVisionError as error:
            raise HTTPException(400, str(error)) from error
        return {
            "regions": [
                {
                    "label": query.region.label,
                    "bbox": [round(value, 1) for value in query.region.bbox],
                    "det_score": round(query.region.det_score, 4),
                    "matches": [_match_payload(match) for match in query.matches],
                }
                for query in queries
            ]
        }

    @app.get("/search-text")
    def search_text(
        q: str = Query(..., min_length=1, description="what to look for, in words"),
        top_k: int = Query(default=10, ge=1, le=200),
        min_score: float = Query(default=0.0, ge=-1.0, le=1.0),
        space: str = Query(default="visual"),
        label: Optional[list[str]] = Query(default=None),
    ) -> dict[str, Any]:
        try:
            matches = index.search_text(
                q, top_k=top_k, min_score=min_score, space=space, labels=label
            )
        except TextQueryUnsupported as error:
            raise HTTPException(501, str(error)) from error
        except HinowVisionError as error:
            raise HTTPException(400, str(error)) from error
        return {"matches": [_match_payload(match) for match in matches]}

    return app


def main(argv: Optional[list[str]] = None) -> int:  # pragma: no cover - thin wrapper
    parser = argparse.ArgumentParser(prog="python -m hinow_vision.server")
    parser.add_argument("--db", default="hinow_vision.db")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    import uvicorn

    with ImageIndex(args.db) as index:
        uvicorn.run(create_app(index), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
