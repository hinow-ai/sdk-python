# imgsim

Register a pile of images once, then send in a new one and get back the images
that look like it — or the name of the person in it.

Everything runs locally: the models are downloaded once and then used offline,
and the whole index is a single SQLite file you can copy, back up or inspect
with any SQLite client. No vector database to operate, no API keys.

```python
from imgsim import ImageIndex

index = ImageIndex("photos.db")

index.add_dir("./catalogue")  # register the collection
index.add("./team/ana-1.jpg", person="Ana Souza")  # register a face

index.search("./query.jpg")  # -> images that look like this one
index.identify("./query.jpg")  # -> which enrolled people are in this photo
```

## The two search modes

An image can be indexed into two independent spaces, and you pick which
question you are asking at query time.

| | `search()` — visual | `identify()` / `search_faces()` — face |
|---|---|---|
| Question | "what looks like this?" | "who is this?" |
| Model | CLIP ViT-B/32 (local) | InsightFace `buffalo_l` / ArcFace (local) |
| Sees | scene, objects, colours, composition | the face itself |
| Vectors per image | one | one per detected face |
| Good for | catalogues, products, duplicates, moodboards | access control, photo libraries, attendance |
| Ignores | — | clothing, background, lighting |

Both spaces live in the same index, so the same photo can answer both
questions. Use `spaces=["visual"]` or `spaces=["face"]` when you only need one
— it skips loading the other model entirely.

## Install

```bash
pip install "imgsim[all]"     # both modes plus the HTTP server
```

Or take only what you need — the extras are independent:

```bash
pip install "imgsim[visual]"  # whole-image similarity (CLIP, pulls in torch)
pip install "imgsim[face]"    # face recognition (InsightFace on onnxruntime)
pip install "imgsim[server]"  # the optional HTTP API
```

Python 3.9 or newer. Model weights (~600 MB for CLIP, ~330 MB for buffalo_l)
download on first use into `~/.cache/imgsim`; set `IMGSIM_CACHE_DIR` to move
them. After that, nothing touches the network.

## Command line

```bash
# register
imgsim -d photos.db add-dir ./catalogue --spaces visual
imgsim -d photos.db add ./team/ana-*.jpg --person "Ana Souza"

# ask
imgsim -d photos.db search   ./query.jpg -k 5
imgsim -d photos.db identify ./query.jpg
imgsim -d photos.db faces    ./group-photo.jpg   # per-face breakdown

# inspect
imgsim -d photos.db stats
imgsim -d photos.db persons
```

```
$ imgsim -d photos.db search ./query.jpg -k 3
0.9142  /catalogue/chair-oak-front.jpg
0.8770  /catalogue/chair-oak-angle.jpg
0.8014  /catalogue/stool-oak.jpg
```

Add `--json` to any command for machine-readable output.

## Python API

```python
from imgsim import ImageIndex

with ImageIndex("photos.db") as index:
    index.add("./photo.jpg", meta={"sku": "A-100"})

    for match in index.search("./query.jpg", top_k=5):
        print(f"{match.score:.3f}  {match.image.path}  {match.image.meta}")

    for person in index.identify("./query.jpg"):
        print(f"{person.person} ({person.score:.3f}) in {len(person.matches)} photos")
```

Useful details:

- **Re-adding is free.** A path already in the index is skipped per space, so
  re-running `add_dir` on a growing folder only embeds what is new. Pass
  `reindex=True` to force a rewrite.
- **The query never matches itself.** Images whose bytes are already indexed
  are excluded; pass `exclude_self=False` to keep them.
- **Label later.** `index.label("./photo.jpg", "Ana Souza")` names the faces in
  an image that was already indexed anonymously.
- **In-memory sources work.** `index.add(raw_bytes, path="uploads/x.jpg")`
  accepts bytes or a PIL image, as long as you give it an identifying path.
- **Group photos.** `identify()` reads the largest face by default; pass
  `max_faces=None` to consider everyone in the frame.

### Tuning the face threshold

`identify()` and `search_faces()` only return faces above a cosine similarity
threshold, `0.35` by default. Above it, two embeddings are treated as the same
person. Raise it to cut false positives, lower it to catch more:

```python
index = ImageIndex("photos.db", face_threshold=0.45)
index.identify("./query.jpg", min_score=0.5)  # or per query
```

Tune it against your own photos: enrol a few people, run known matches and
known strangers through `search_faces()`, and pick a value that separates them.
The gap is usually wide. Measured on the sample photos bundled with
InsightFace, enrolling one crop of a face and querying with the same face
rescaled to 55%, rotated 9 degrees, darkened to 70% brightness and re-saved as
JPEG quality 55:

```
0.8493  Person A     <- the same person, heavily degraded
0.0812  (unlabelled)
-0.0275 Person B     <- a different person
```

Same person scores an order of magnitude above everyone else, so anything
between roughly 0.3 and 0.6 separates them cleanly on this data.

### Gotchas

**Already-cropped portraits.** A tight crop — an ID photo, or a pre-aligned
112x112 face — gives the detector no margin and comes back with zero faces.
`InsightFaceEncoder` notices this and retries once on a padded copy, mapping
the box back to the original coordinates, which recovers those images. Pass
`retry_padded=False` to skip the second pass if you know your inputs are
ordinary photographs and want the throughput.

**Detection comes first.** A face too small, too blurred or too far from the
camera is never embedded, so it can never match. If `identify()` raises
`NoFaceDetected`, the problem is the detector, not the threshold.

**One encoder per index.** Vectors are tagged with the encoder that produced
them, so switching models means the old vectors stop being visible to queries.
Re-index with `reindex=True` after a model change.

## HTTP API

```bash
pip install "imgsim[server]"
python -m imgsim.server --db photos.db --port 8000
```

```bash
curl -F file=@query.jpg "http://localhost:8000/search?top_k=5"
curl -F file=@query.jpg "http://localhost:8000/identify"
curl -F file=@new.jpg -F person="Ana Souza" "http://localhost:8000/images"
```

| Method | Path | Does |
|---|---|---|
| `POST` | `/images` | index an uploaded image, optionally under a person |
| `POST` | `/search` | visually similar images |
| `POST` | `/identify` | enrolled people in the photo |
| `GET` | `/persons` | who is enrolled |
| `GET` | `/stats` | what the index holds |

Interactive docs are at `/docs`.

## How it works

Every image becomes one or more unit-length float32 vectors, stored as blobs in
SQLite alongside its metadata. A query is embedded the same way, and search is a
single matrix–vector product: because the vectors are normalised, the dot
product *is* the cosine similarity. Results are ranked with `argpartition`, so
only the top-k are fully sorted.

Search is **exact** — every stored vector is compared. That is the right
trade-off up to a few hundred thousand vectors (a 100k × 512 index is ~200 MB of
RAM and a few milliseconds per query), and it means no approximate-index tuning,
no recall cliff, and no extra dependency. Beyond that scale, the `Store.search`
method is the single place to swap in an ANN backend.

Encoders are duck-typed (`VisualEncoder` and `FaceEncoder` protocols in
`imgsim.encoders.base`), so a different model — or a hosted embedding endpoint —
drops in without touching the index:

```python
index = ImageIndex("photos.db", visual_encoder=MyEncoder())
```

Vectors are tagged with the encoder that produced them, so swapping models
cannot silently mix incompatible embeddings: queries only see vectors from the
encoder they were made with.

## Layout

```
src/imgsim/
├── index.py          ImageIndex — add, search, identify, label
├── store.py          SQLite storage and exact cosine search
├── cli.py            the imgsim command
├── server.py         optional FastAPI app
├── types.py          Match, PersonMatch, ImageRecord, Face
└── encoders/
    ├── base.py       encoder protocols and image helpers
    ├── clip.py       CLIP whole-image encoder
    └── face.py       InsightFace face encoder
```

## Development

```bash
pip install -e ".[dev]"
pytest          # runs against fake encoders — no model downloads
ruff check .
```

The default suite substitutes deterministic stand-in encoders that honour the
same protocols, so the store, index and CLI are all covered in under a second
without downloading half a gigabyte of weights.

The checks in `tests/test_real_models.py` run against the actual models and are
skipped unless you ask for them:

```bash
IMGSIM_REAL_MODELS=1 pytest    # downloads weights on first run
```

## Licence

MIT
