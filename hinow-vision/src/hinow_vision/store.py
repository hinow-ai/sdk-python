"""SQLite-backed storage for images, people and their embeddings.

One file holds everything: metadata in tables, embeddings as float32 blobs.
Search is exact — every stored vector is compared against the query — which is
the right trade-off up to a few hundred thousand vectors and keeps the index
dependency-free and inspectable with any SQLite client.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .errors import DimensionMismatch, ImageNotIndexed
from .types import ImageRecord

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    path       TEXT    NOT NULL UNIQUE,
    sha256     TEXT    NOT NULL,
    width      INTEGER NOT NULL,
    height     INTEGER NOT NULL,
    meta       TEXT    NOT NULL DEFAULT '{}',
    created_at TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_images_sha256 ON images(sha256);

CREATE TABLE IF NOT EXISTS persons (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT    NOT NULL UNIQUE,
    created_at TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS vectors (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id  INTEGER NOT NULL REFERENCES images(id)  ON DELETE CASCADE,
    person_id INTEGER          REFERENCES persons(id) ON DELETE SET NULL,
    space     TEXT    NOT NULL,
    encoder   TEXT    NOT NULL,
    dim       INTEGER NOT NULL,
    vector    BLOB    NOT NULL,
    extra     TEXT    NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_vectors_space   ON vectors(space, encoder);
CREATE INDEX IF NOT EXISTS idx_vectors_image   ON vectors(image_id);
CREATE INDEX IF NOT EXISTS idx_vectors_person  ON vectors(person_id);
"""


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    """The on-disk index. Thread-safe; one instance per index file is enough."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        if str(self.path) != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
        # (space, encoder) -> (vector row ids, stacked unit vectors)
        self._cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        self._migrate()

    # ---------------------------------------------------------------- schema

    def _migrate(self) -> None:
        with self._lock:
            self._conn.executescript(_SCHEMA)
            version = self._conn.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            elif version > SCHEMA_VERSION:
                raise RuntimeError(
                    f"index at {self.path} was written by a newer hinow-vision "
                    f"(schema v{version}, this build understands v{SCHEMA_VERSION})"
                )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
            self._cache.clear()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _invalidate(self, space: str | None = None) -> None:
        if space is None:
            self._cache.clear()
        else:
            for key in [k for k in self._cache if k[0] == space]:
                del self._cache[key]

    # ---------------------------------------------------------------- images

    def add_image(
        self,
        path: str,
        sha256: str,
        width: int,
        height: int,
        meta: dict[str, Any] | None = None,
    ) -> ImageRecord:
        """Insert an image, or return the existing row if the path is known."""
        with self._lock:
            existing = self.get_image(path)
            if existing is not None:
                return existing
            cursor = self._conn.execute(
                "INSERT INTO images (path, sha256, width, height, meta, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (path, sha256, width, height, json.dumps(meta or {}), _utcnow()),
            )
            self._conn.commit()
            return ImageRecord(
                id=int(cursor.lastrowid),
                path=path,
                sha256=sha256,
                width=width,
                height=height,
                meta=dict(meta or {}),
            )

    def get_image(self, path: str) -> ImageRecord | None:
        row = self._conn.execute("SELECT * FROM images WHERE path = ?", (path,)).fetchone()
        return _row_to_image(row) if row else None

    def get_image_by_id(self, image_id: int) -> ImageRecord | None:
        row = self._conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
        return _row_to_image(row) if row else None

    def find_by_sha256(self, sha256: str) -> list[ImageRecord]:
        rows = self._conn.execute("SELECT * FROM images WHERE sha256 = ?", (sha256,)).fetchall()
        return [_row_to_image(row) for row in rows]

    def images(self) -> list[ImageRecord]:
        rows = self._conn.execute("SELECT * FROM images ORDER BY id").fetchall()
        return [_row_to_image(row) for row in rows]

    def remove_image(self, path: str) -> bool:
        """Delete an image and, by cascade, all of its vectors."""
        with self._lock:
            cursor = self._conn.execute("DELETE FROM images WHERE path = ?", (path,))
            self._conn.commit()
            if cursor.rowcount:
                self._invalidate()
                return True
            return False

    # --------------------------------------------------------------- persons

    def person_id(self, name: str, *, create: bool = True) -> int | None:
        with self._lock:
            row = self._conn.execute("SELECT id FROM persons WHERE name = ?", (name,)).fetchone()
            if row is not None:
                return int(row["id"])
            if not create:
                return None
            cursor = self._conn.execute(
                "INSERT INTO persons (name, created_at) VALUES (?, ?)", (name, _utcnow())
            )
            self._conn.commit()
            return int(cursor.lastrowid)

    def persons(self) -> list[tuple[str, int]]:
        """Every enrolled person with how many face vectors they own."""
        rows = self._conn.execute(
            "SELECT p.name AS name, COUNT(v.id) AS faces FROM persons p"
            " LEFT JOIN vectors v ON v.person_id = p.id"
            " GROUP BY p.id ORDER BY p.name"
        ).fetchall()
        return [(row["name"], int(row["faces"])) for row in rows]

    def label_image_faces(self, image_id: int, person: str) -> int:
        """Attach every face vector of an already-indexed image to a person."""
        with self._lock:
            if self.get_image_by_id(image_id) is None:
                raise ImageNotIndexed(f"no image with id {image_id}")
            cursor = self._conn.execute(
                "UPDATE vectors SET person_id = ? WHERE image_id = ? AND space = 'face'",
                (self.person_id(person), image_id),
            )
            self._conn.commit()
            return cursor.rowcount

    # --------------------------------------------------------------- vectors

    def add_vector(
        self,
        image_id: int,
        space: str,
        encoder: str,
        vector: np.ndarray,
        *,
        person: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> int:
        vector = np.asarray(vector, dtype=np.float32).ravel()
        with self._lock:
            expected = self.dim_of(space, encoder)
            if expected is not None and expected != vector.size:
                raise DimensionMismatch(
                    f"{space}/{encoder} stores {expected}-d vectors, got {vector.size}-d"
                )
            cursor = self._conn.execute(
                "INSERT INTO vectors (image_id, person_id, space, encoder, dim, vector, extra)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    image_id,
                    self.person_id(person) if person else None,
                    space,
                    encoder,
                    vector.size,
                    vector.tobytes(),
                    json.dumps(extra or {}),
                ),
            )
            self._conn.commit()
            self._invalidate(space)
            return int(cursor.lastrowid)

    def dim_of(self, space: str, encoder: str) -> int | None:
        row = self._conn.execute(
            "SELECT dim FROM vectors WHERE space = ? AND encoder = ? LIMIT 1", (space, encoder)
        ).fetchone()
        return int(row["dim"]) if row else None

    def has_vectors(self, image_id: int, space: str, encoder: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM vectors WHERE image_id = ? AND space = ? AND encoder = ? LIMIT 1",
            (image_id, space, encoder),
        ).fetchone()
        return row is not None

    def count_vectors(self, space: str | None = None) -> int:
        if space is None:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM vectors").fetchone()
        else:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM vectors WHERE space = ?", (space,)
            ).fetchone()
        return int(row["n"])

    def encoders(self, space: str | None = None) -> list[tuple[str, str, int]]:
        """(space, encoder, vector count) for everything stored."""
        sql = "SELECT space, encoder, COUNT(*) AS n FROM vectors"
        params: tuple[Any, ...] = ()
        if space is not None:
            sql += " WHERE space = ?"
            params = (space,)
        sql += " GROUP BY space, encoder ORDER BY space, encoder"
        rows = self._conn.execute(sql, params).fetchall()
        return [(row["space"], row["encoder"], int(row["n"])) for row in rows]

    def labels(self, space: str = "region") -> list[tuple[str, int]]:
        """Every region label in the index with how many vectors carry it."""
        rows = self._conn.execute(
            "SELECT json_extract(extra, '$.label') AS label, COUNT(*) AS n"
            " FROM vectors WHERE space = ? AND json_extract(extra, '$.label') IS NOT NULL"
            " GROUP BY label ORDER BY n DESC, label",
            (space,),
        ).fetchall()
        return [(row["label"], int(row["n"])) for row in rows]

    # ---------------------------------------------------------------- search

    def _matrix(self, space: str, encoder: str) -> tuple[np.ndarray, np.ndarray]:
        """All vectors of one space/encoder as an (N, D) matrix, cached."""
        key = (space, encoder)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        rows = self._conn.execute(
            "SELECT id, vector, dim FROM vectors WHERE space = ? AND encoder = ? ORDER BY id",
            (space, encoder),
        ).fetchall()
        if not rows:
            empty = (np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.float32))
            self._cache[key] = empty
            return empty

        dim = int(rows[0]["dim"])
        ids = np.fromiter((int(row["id"]) for row in rows), dtype=np.int64, count=len(rows))
        # One contiguous buffer beats stacking N small arrays.
        matrix = np.frombuffer(b"".join(row["vector"] for row in rows), dtype=np.float32)
        matrix = matrix.reshape(len(rows), dim)
        self._cache[key] = (ids, matrix)
        return ids, matrix

    def search(
        self,
        space: str,
        encoder: str,
        query: np.ndarray,
        top_k: int = 10,
        *,
        min_score: float = -1.0,
        exclude_image_ids: Sequence[int] = (),
        persons_only: bool = False,
        labels: Sequence[str] = (),
    ) -> list[sqlite3.Row]:
        """Return the closest stored vectors, best first.

        Rows carry the joined image and person columns plus a ``score`` key
        holding the cosine similarity. Vectors are unit length on the way in, so
        the dot product *is* the cosine.
        """
        query = np.asarray(query, dtype=np.float32).ravel()
        ids, matrix = self._matrix(space, encoder)
        if ids.size == 0:
            return []
        if matrix.shape[1] != query.size:
            raise DimensionMismatch(
                f"{space}/{encoder} stores {matrix.shape[1]}-d vectors, query is {query.size}-d"
            )

        scores = matrix @ query

        keep = scores >= min_score
        if not keep.all():
            ids, scores = ids[keep], scores[keep]
        if ids.size == 0:
            return []

        # Over-fetch, because rows are dropped after ranking by the SQL filters
        # below (excluded images, unlabelled faces).
        needs_filtering = bool(exclude_image_ids) or persons_only or bool(labels)
        fetch = min(ids.size, max(top_k * 4, top_k + 32) if needs_filtering else top_k)
        # argpartition finds the top `fetch` without sorting all N.
        top = (
            np.argpartition(-scores, fetch - 1)[:fetch] if fetch < ids.size else np.arange(ids.size)
        )
        top = top[np.argsort(-scores[top], kind="stable")]

        by_id = {int(ids[i]): float(scores[i]) for i in top}
        rows = self._rows_for(list(by_id), exclude_image_ids, persons_only, labels)
        results = [_with_score(row, by_id[int(row["id"])]) for row in rows]
        results.sort(key=lambda row: row["score"], reverse=True)

        if needs_filtering and len(results) < top_k and fetch < ids.size:
            # The over-fetch was not enough; fall back to ranking everything.
            order = np.argsort(-scores, kind="stable")
            by_id = {int(ids[i]): float(scores[i]) for i in order}
            rows = self._rows_for(list(by_id), exclude_image_ids, persons_only, labels)
            results = [_with_score(row, by_id[int(row["id"])]) for row in rows]
            results.sort(key=lambda row: row["score"], reverse=True)

        return results[:top_k]

    def _rows_for(
        self,
        vector_ids: Sequence[int],
        exclude_image_ids: Sequence[int],
        persons_only: bool,
        labels: Sequence[str] = (),
    ) -> list[sqlite3.Row]:
        if not vector_ids:
            return []
        sql = (
            "SELECT v.id AS id, v.image_id AS image_id, v.space AS space, v.extra AS extra,"
            "       p.name AS person,"
            "       i.path AS path, i.sha256 AS sha256, i.width AS width,"
            "       i.height AS height, i.meta AS meta"
            " FROM vectors v"
            " JOIN images i ON i.id = v.image_id"
            " LEFT JOIN persons p ON p.id = v.person_id"
            f" WHERE v.id IN ({','.join('?' * len(vector_ids))})"
        )
        params: list[Any] = list(vector_ids)
        if exclude_image_ids:
            sql += f" AND v.image_id NOT IN ({','.join('?' * len(exclude_image_ids))})"
            params.extend(exclude_image_ids)
        if persons_only:
            sql += " AND v.person_id IS NOT NULL"
        if labels:
            # The label lives in the vector's JSON extra, not in a column: it is
            # a property of the detected region, not of the image.
            sql += f" AND json_extract(v.extra, '$.label') IN ({','.join('?' * len(labels))})"
            params.extend(labels)
        return self._conn.execute(sql, params).fetchall()


def _row_to_image(row: sqlite3.Row) -> ImageRecord:
    return ImageRecord(
        id=int(row["id"]),
        path=row["path"],
        sha256=row["sha256"],
        width=int(row["width"]),
        height=int(row["height"]),
        meta=json.loads(row["meta"] or "{}"),
    )


def _with_score(row: sqlite3.Row, score: float) -> dict[str, Any]:
    data = dict(row)
    data["score"] = score
    return data
