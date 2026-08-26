"""Optional HTTP API: POST an image, get similar images or a person back.

Run it with::

    pip install 'imgsim[server]'
    python -m imgsim.server --db photos.db --port 8000

Endpoints:

``POST /search``    multipart ``file`` -> visually similar images
``POST /identify``  multipart ``file`` -> enrolled people in the photo
``POST /images``    multipart ``file`` (+ optional ``person``) -> index it
``GET  /stats``     what the index holds
"""

from __future__ import annotations

import argparse
from typing import Any

from .errors import ImgsimError, NoFaceDetected
from .index import ImageIndex


def _match_payload(match) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "score": round(match.score, 4),
        "path": match.image.path,
        "space": match.space,
        "meta": match.image.meta,
    }
    if match.person:
        payload["person"] = match.person
    if match.bbox:
        payload["bbox"] = [round(value, 1) for value in match.bbox]
    return payload


def create_app(index: ImageIndex):
    """Build a FastAPI app serving an already-open index."""
    try:
        from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise ImgsimError(
            "the HTTP server needs extra dependencies. Install them with: "
            "pip install 'imgsim[server]'"
        ) from exc

    app = FastAPI(title="imgsim", description="Image similarity and face search.")

    @app.get("/stats")
    def stats() -> dict[str, Any]:
        return index.stats()

    @app.get("/persons")
    def persons() -> list[dict[str, Any]]:
        return [{"person": name, "faces": count} for name, count in index.persons()]

    @app.post("/images")
    async def add_image(
        file: UploadFile = File(...),
        person: str | None = Form(default=None),
        path: str | None = Form(default=None),
    ) -> dict[str, Any]:
        payload = await file.read()
        key = path or file.filename
        if not key:
            raise HTTPException(400, "the upload needs a filename, or an explicit path field")
        try:
            result = index.add(payload, path=key, person=person)
        except ImgsimError as error:
            raise HTTPException(400, str(error)) from error
        return {
            "path": result.image.path,
            "visual": result.visual,
            "faces": result.faces,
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
        except ImgsimError as error:
            raise HTTPException(400, str(error)) from error
        return {"matches": [_match_payload(match) for match in matches]}

    @app.post("/identify")
    async def identify(
        file: UploadFile = File(...),
        top_k: int = Query(default=5, ge=1, le=100),
        min_score: float | None = Query(default=None, ge=-1.0, le=1.0),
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
        except ImgsimError as error:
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

    return app


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - thin wrapper
    parser = argparse.ArgumentParser(prog="python -m imgsim.server")
    parser.add_argument("--db", default="imgsim.db")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    import uvicorn

    with ImageIndex(args.db) as index:
        uvicorn.run(create_app(index), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
