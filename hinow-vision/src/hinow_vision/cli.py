"""Command line interface: ``hinow-vision add|search|identify|...``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from . import __version__
from .encoders import DEFAULT_SPACES, SPACES
from .errors import HinowVisionError
from .index import DEFAULT_FACE_THRESHOLD, ImageIndex

DEFAULT_DB = "hinow_vision.db"
#: Text-to-image scores are much lower than image-to-image ones; see search_text.
DEFAULT_TEXT_MIN_SCORE = 0.0


def _parse_meta(pairs: Sequence[str]) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep:
            raise argparse.ArgumentTypeError(f"--meta expects key=value, got {pair!r}")
        meta[key] = value
    return meta


def _spaces(value: str) -> list[str]:
    spaces = [part.strip() for part in value.split(",") if part.strip()]
    unknown = [space for space in spaces if space not in SPACES]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown space(s) {', '.join(unknown)}; expected {', '.join(SPACES)}"
        )
    return spaces or list(DEFAULT_SPACES)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hinow-vision",
        description="Index images, then find similar ones or identify who is in them.",
    )
    parser.add_argument("--version", action="version", version=f"hinow-vision {__version__}")
    parser.add_argument(
        "-d", "--db", default=DEFAULT_DB, help=f"index file (default: {DEFAULT_DB})"
    )
    parser.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    sub = parser.add_subparsers(dest="command", required=True)

    add = sub.add_parser("add", help="index image files")
    add.add_argument("paths", nargs="+")
    add.add_argument("--person", help="name of the person these photos show")
    add.add_argument("--meta", action="append", default=[], metavar="KEY=VALUE")
    add.add_argument("--spaces", type=_spaces, default=list(DEFAULT_SPACES))
    add.add_argument("--reindex", action="store_true", help="re-embed already indexed images")

    add_dir = sub.add_parser("add-dir", help="index every image under a directory")
    add_dir.add_argument("directory")
    add_dir.add_argument("--person")
    add_dir.add_argument("--spaces", type=_spaces, default=list(DEFAULT_SPACES))
    add_dir.add_argument("--no-recursive", dest="recursive", action="store_false")
    add_dir.add_argument("--reindex", action="store_true")

    search = sub.add_parser("search", help="find visually similar images")
    search.add_argument("image")
    search.add_argument("-k", "--top-k", type=int, default=10)
    search.add_argument("--min-score", type=float, default=0.0)
    search.add_argument("--include-self", dest="exclude_self", action="store_false")

    identify = sub.add_parser("identify", help="find which enrolled people are in an image")
    identify.add_argument("image")
    identify.add_argument("-k", "--top-k", type=int, default=5)
    identify.add_argument("--min-score", type=float, default=DEFAULT_FACE_THRESHOLD)
    identify.add_argument(
        "--all-faces",
        dest="max_faces",
        action="store_const",
        const=None,
        default=1,
        help="consider every face, not just the largest",
    )
    identify.add_argument("--include-self", dest="exclude_self", action="store_false")

    faces = sub.add_parser("faces", help="per-face matches for an image")
    faces.add_argument("image")
    faces.add_argument("-k", "--top-k", type=int, default=10)
    faces.add_argument("--min-score", type=float, default=DEFAULT_FACE_THRESHOLD)
    faces.add_argument("--include-self", dest="exclude_self", action="store_false")

    regions = sub.add_parser(
        "regions", help="match each detected object (garment, product) separately"
    )
    regions.add_argument("image")
    regions.add_argument("-k", "--top-k", type=int, default=10)
    regions.add_argument("--min-score", type=float, default=0.0)
    regions.add_argument(
        "--label",
        action="append",
        dest="labels",
        help="only match against this label; repeatable. Default: each region's own label",
    )
    regions.add_argument("--include-self", dest="exclude_self", action="store_false")

    search_text = sub.add_parser("search-text", help='find images by description, e.g. "red dress"')
    search_text.add_argument("text")
    search_text.add_argument("-k", "--top-k", type=int, default=10)
    search_text.add_argument("--min-score", type=float, default=DEFAULT_TEXT_MIN_SCORE)
    search_text.add_argument(
        "--space",
        default="visual",
        choices=list(SPACES),
        help="visual matches whole images, region matches cropped objects",
    )
    search_text.add_argument("--label", action="append", dest="labels")

    sub.add_parser("labels", help="list the region labels held in the index")

    label = sub.add_parser("label", help="name the person in an indexed image")
    label.add_argument("image")
    label.add_argument("person")

    remove = sub.add_parser("remove", help="drop an image from the index")
    remove.add_argument("image")

    sub.add_parser("persons", help="list enrolled people")
    sub.add_parser("stats", help="show what the index holds")

    return parser


def _print(payload: Any, lines: Sequence[str], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        for line in lines:
            print(line)


def _match_payload(match) -> dict[str, Any]:
    data: dict[str, Any] = {
        "score": round(match.score, 4),
        "path": match.image.path,
        "space": match.space,
    }
    if match.person:
        data["person"] = match.person
    if match.label:
        data["label"] = match.label
    if match.bbox:
        data["bbox"] = [round(value, 1) for value in match.bbox]
    return data


def _run(args: argparse.Namespace, index: ImageIndex) -> int:
    command = args.command

    if command == "add":
        results = index.add_paths(
            args.paths,
            person=args.person,
            meta=_parse_meta(args.meta),
            spaces=args.spaces,
            reindex=args.reindex,
        )
        payload = [
            {
                "path": result.image.path,
                "visual": result.visual,
                "faces": result.faces,
                "regions": result.regions,
                "skipped": result.skipped,
            }
            for result in results
        ]
        lines = [
            f"{'skipped' if r.skipped else 'indexed'}  {r.image.path}"
            + ("" if r.skipped else f"  visual={r.visual} faces={r.faces} regions={r.regions}")
            for r in results
        ]
        lines.append(f"-- {sum(not r.skipped for r in results)}/{len(results)} indexed")
        _print(payload, lines, args.json)
        return 0

    if command == "add-dir":
        results = index.add_dir(
            args.directory,
            recursive=args.recursive,
            person=args.person,
            spaces=args.spaces,
            reindex=args.reindex,
        )
        indexed = sum(not r.skipped for r in results)
        payload = {
            "found": len(results),
            "indexed": indexed,
            "faces": sum(r.faces for r in results),
        }
        _print(
            payload,
            [f"indexed {indexed}/{len(results)} images, {payload['faces']} faces"],
            args.json,
        )
        return 0

    if command == "search":
        matches = index.search(
            args.image,
            top_k=args.top_k,
            min_score=args.min_score,
            exclude_self=args.exclude_self,
        )
        _print(
            [_match_payload(m) for m in matches],
            [f"{m.score:.4f}  {m.image.path}" for m in matches] or ["no matches"],
            args.json,
        )
        return 0

    if command == "identify":
        people = index.identify(
            args.image,
            top_k=args.top_k,
            min_score=args.min_score,
            max_faces=args.max_faces,
            exclude_self=args.exclude_self,
        )
        payload = [
            {
                "person": person.person,
                "score": round(person.score, 4),
                "photos": len(person.matches),
                "best_match": person.matches[0].image.path if person.matches else None,
            }
            for person in people
        ]
        lines = [
            f"{person.score:.4f}  {person.person}  ({len(person.matches)} photo(s))"
            for person in people
        ] or ["no known person matched"]
        _print(payload, lines, args.json)
        return 0

    if command == "faces":
        queries = index.search_faces(
            args.image,
            top_k=args.top_k,
            min_score=args.min_score,
            exclude_self=args.exclude_self,
        )
        payload = [
            {
                "bbox": [round(v, 1) for v in query.face.bbox],
                "det_score": round(query.face.det_score, 4),
                "matches": [_match_payload(m) for m in query.matches],
            }
            for query in queries
        ]
        lines: list[str] = []
        for position, query in enumerate(queries, start=1):
            box = ", ".join(f"{v:.0f}" for v in query.face.bbox)
            lines.append(f"face {position} [{box}] det={query.face.det_score:.2f}")
            lines.extend(
                f"    {m.score:.4f}  {m.image.path}" + (f"  ({m.person})" if m.person else "")
                for m in query.matches
            ) or lines.append("    no matches")
        _print(payload, lines, args.json)
        return 0

    if command == "regions":
        queries = index.search_regions(
            args.image,
            top_k=args.top_k,
            min_score=args.min_score,
            labels=args.labels,
            exclude_self=args.exclude_self,
        )
        payload = [
            {
                "label": query.region.label,
                "bbox": [round(v, 1) for v in query.region.bbox],
                "det_score": round(query.region.det_score, 4),
                "matches": [_match_payload(m) for m in query.matches],
            }
            for query in queries
        ]
        lines: list[str] = []
        for query in queries:
            box = ", ".join(f"{v:.0f}" for v in query.region.bbox)
            lines.append(f"{query.region.label}  [{box}]  det={query.region.det_score:.2f}")
            if query.matches:
                lines.extend(f"    {m.score:.4f}  {m.image.path}" for m in query.matches)
            else:
                lines.append("    no matches")
        _print(payload, lines or ["nothing detected"], args.json)
        return 0

    if command == "search-text":
        matches = index.search_text(
            args.text,
            top_k=args.top_k,
            min_score=args.min_score,
            space=args.space,
            labels=args.labels,
        )
        _print(
            [_match_payload(m) for m in matches],
            [
                f"{m.score:.4f}  {m.image.path}" + (f"  ({m.label})" if m.label else "")
                for m in matches
            ]
            or ["no matches"],
            args.json,
        )
        return 0

    if command == "labels":
        labels = index.labels()
        _print(
            [{"label": name, "vectors": count} for name, count in labels],
            [f"{count:>5}  {name}" for name, count in labels] or ["no regions indexed"],
            args.json,
        )
        return 0

    if command == "label":
        count = index.label(args.image, args.person)
        _print(
            {"person": args.person, "faces": count},
            [f"labelled {count} face(s) as {args.person}"],
            args.json,
        )
        return 0

    if command == "remove":
        removed = index.remove(args.image)
        _print({"removed": removed}, ["removed" if removed else "not in the index"], args.json)
        return 0 if removed else 1

    if command == "persons":
        people = index.persons()
        _print(
            [{"person": name, "faces": count} for name, count in people],
            [f"{count:>5}  {name}" for name, count in people] or ["no people enrolled"],
            args.json,
        )
        return 0

    if command == "stats":
        stats = index.stats()
        lines = [
            f"index    {stats['path']}",
            f"images   {stats['images']}",
            f"vectors  {stats['vectors']} (visual {stats['visual_vectors']},"
            f" face {stats['face_vectors']}, region {stats['region_vectors']})",
            f"persons  {stats['persons']}",
        ]
        lines.extend(
            f"encoder  {item['space']:<7} {item['encoder']}  ({item['vectors']})"
            for item in stats["encoders"]
        )
        _print(stats, lines, args.json)
        return 0

    raise AssertionError(f"unhandled command {command!r}")  # pragma: no cover


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        with ImageIndex(args.db) as index:
            return _run(args, index)
    except HinowVisionError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
