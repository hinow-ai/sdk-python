# hinow-vision

Register a pile of images once, then ask three different questions of them:
what *looks* like this, *who* is this, and *which garment* is this.

Everything runs locally: the models are downloaded once and then used offline,
and the whole index is a single SQLite file you can copy, back up or inspect
with any SQLite client. No vector database to operate, no API keys.

```python
from hinow_vision import ImageIndex

index = ImageIndex("photos.db")

index.add_dir("./catalogue")  # register the collection
index.add("./team/ana-1.jpg", person="Ana Souza")  # register a face
index.add_dir("./products", spaces=["visual", "region"])  # register garments

index.search("./query.jpg")  # images that look like this one
index.identify("./query.jpg")  # which enrolled people are in it
index.search_regions("./outfit.jpg")  # each garment, matched one by one
index.search_text("blue denim jacket")  # find it by description
```

## The three search modes

An image can be indexed into three independent spaces, and you pick which
question you are asking at query time.

| | `visual` | `face` | `region` |
|---|---|---|---|
| Question | "what looks like this?" | "who is this?" | "where can I buy this jacket?" |
| Query with | `search()`, `search_text()` | `identify()`, `search_faces()` | `search_regions()`, `search_text(space="region")` |
| Model | CLIP ViT-B/32 | InsightFace `buffalo_l` / ArcFace | open-vocabulary detector into CLIP |
| Sees | the whole picture | the face itself | one detected object at a time |
| Vectors per image | one | one per detected face | one per detected object |
| Good for | catalogues, duplicates, moodboards | access control, photo libraries | clothing, products, parts |
| Ignores | — | clothing, background, lighting | everything outside the box |

All three live in the same index, so one photo can answer all three questions.

**Why `region` exists.** A whole-image embedding of someone wearing a jacket is
dominated by the person, the pose and the background — the jacket is a fraction
of the pixels. Detecting the garment, cropping it and embedding *that* is what
puts two photos of the same jacket next to each other, whether one is a studio
shot on white and the other a phone photo on a street.

**`visual` and `face` are indexed by default; `region` is opt-in**, because it
runs a detector on every image and that costs real time. Ask for it explicitly:

```python
index.add("./photo.jpg", spaces=["visual", "region"])
```

## Install

```bash
pip install "hinow-vision[all]"     # all three modes plus the HTTP server
```

Or take only what you need — the extras are independent:

```bash
pip install "hinow-vision[visual]"  # whole-image + text search (CLIP, pulls in torch)
pip install "hinow-vision[face]"    # face recognition (InsightFace on onnxruntime)
pip install "hinow-vision[region]"  # per-object search (detector + CLIP)
pip install "hinow-vision[server]"  # the optional HTTP API
```

Python 3.9 or newer. Model weights (~600 MB for CLIP, ~330 MB for buffalo_l,
~600 MB for the detector) download on first use into `~/.cache/hinow-vision`;
set `HINOW_VISION_CACHE_DIR` to move them. After that, nothing touches the
network.

## Command line

```bash
# register
hinow-vision -d photos.db add-dir ./catalogue --spaces visual
hinow-vision -d photos.db add ./team/ana-*.jpg --person "Ana Souza"
hinow-vision -d photos.db add-dir ./products --spaces visual,region

# ask
hinow-vision -d photos.db search      ./query.jpg -k 5
hinow-vision -d photos.db identify    ./query.jpg
hinow-vision -d photos.db faces       ./group-photo.jpg
hinow-vision -d photos.db regions     ./outfit.jpg
hinow-vision -d photos.db regions     ./outfit.jpg --label jacket --label coat
hinow-vision -d photos.db search-text "blue denim jacket"
hinow-vision -d photos.db search-text "red dress" --space region --label dress

# inspect
hinow-vision -d photos.db stats
hinow-vision -d photos.db persons
hinow-vision -d photos.db labels
```

```
$ hinow-vision -d photos.db search ./query.jpg -k 3
0.9142  /catalogue/chair-oak-front.jpg
0.8770  /catalogue/chair-oak-angle.jpg
0.8014  /catalogue/stool-oak.jpg

$ hinow-vision -d photos.db regions ./outfit.jpg
jacket  [112, 88, 402, 511]  det=0.41
    0.8814  /products/denim-jacket-front.jpg
    0.8102  /products/denim-jacket-worn.jpg
shoe  [180, 690, 302, 780]  det=0.28
    0.7733  /products/white-sneaker.jpg
```

Add `--json` to any command for machine-readable output.

## Python API

```python
from hinow_vision import ImageIndex

with ImageIndex("photos.db") as index:
    index.add("./photo.jpg", meta={"sku": "A-100"})

    for match in index.search("./query.jpg", top_k=5):
        print(f"{match.score:.3f}  {match.image.path}  {match.image.meta}")

    for person in index.identify("./query.jpg"):
        print(f"{person.person} ({person.score:.3f}) in {len(person.matches)} photos")
```

### Searching for a garment

```python
from hinow_vision import ImageIndex

with ImageIndex("shop.db") as index:
    index.add_dir("./catalogue", spaces=["visual", "region"])

    for query in index.search_regions("./street-photo.jpg"):
        print(f"{query.region.label} at {query.region.bbox}")
        for match in query.matches:
            print(f"   {match.score:.3f}  {match.image.path}")
```

Each detected object is matched **only against its own kind** by default — a
shoe in the index can never come back for a jacket in the query, however
similar the pixels. Widen or narrow that explicitly:

```python
index.search_regions("./photo.jpg", labels=["jacket", "coat"])
```

The vocabulary is plain text, so adding a category needs no retraining:

```python
from hinow_vision import default_region_encoder

encoder = default_region_encoder(labels=["saddle", "stirrup", "bridle"])
index = ImageIndex("tack.db", region_encoder=encoder)
```

### Searching with words

CLIP embeds text into the same space as images, so a phrase is just another
query vector:

```python
index.search_text("a blue denim jacket")  # whole images
index.search_text("a blue denim jacket", space="region")  # cropped garments
index.search_text("blue", space="region", labels=["jacket"])  # and only jackets
```

Searching the `region` space is markedly sharper for catalogue work: the phrase
is compared against the garment alone rather than against a whole photograph
that happens to contain it.

> **Text scores live on a different scale.** A strong text-to-image match is
> typically 0.2–0.35, not the 0.8+ two matching photographs reach. Rank text
> results against each other; never reuse an image-to-image threshold.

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

**Detection bounds everything in the `region` space.** A garment the detector
misses is never embedded and can never match. If `search_regions()` raises
`NoRegionDetected`, widen the vocabulary or lower the detector's `min_score`
before touching anything else — the error message names what it looked for.

**Overlapping labels collapse.** An open-vocabulary detector will happily
return "jacket", "coat" and "shirt" for one rectangle. Boxes overlapping by
more than 65% are merged and the most confident label wins, so one garment
contributes one vector instead of three.

**The domain gap is real.** A studio shot on white and a phone photo on a
street embed further apart than the same garment "should". Cropping closes most
of that gap; if it still hurts, a fashion-tuned CLIP drops into
`default_region_encoder(encoder=...)` without touching anything else.

## HTTP API

```bash
pip install "hinow-vision[server]"
python -m hinow_vision.server --db photos.db --port 8000
```

```bash
curl -F file=@query.jpg "http://localhost:8000/search?top_k=5"
curl -F file=@query.jpg "http://localhost:8000/identify"
curl -F file=@outfit.jpg "http://localhost:8000/regions?label=jacket"
curl -G --data-urlencode "q=blue denim jacket" "http://localhost:8000/search-text"
curl -F file=@new.jpg -F person="Ana Souza" "http://localhost:8000/images"
curl -F file=@sku.jpg -F spaces="visual,region" "http://localhost:8000/images"
```

| Method | Path | Does |
|---|---|---|
| `POST` | `/images` | index an uploaded image, optionally under a person |
| `POST` | `/search` | visually similar images |
| `POST` | `/identify` | enrolled people in the photo |
| `POST` | `/regions` | each detected object, matched separately |
| `GET` | `/search-text` | images matching a description (`?q=`) |
| `GET` | `/persons` | who is enrolled |
| `GET` | `/labels` | which region labels are indexed |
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

Encoders are duck-typed (`VisualEncoder`, `FaceEncoder`, `ObjectDetector` and
`RegionEncoder` protocols in `hinow_vision.encoders.base`), so a different
model — or a hosted embedding endpoint — drops in without touching the index:

```python
index = ImageIndex("photos.db", visual_encoder=MyEncoder())
```

Vectors are tagged with the encoder that produced them, so swapping models
cannot silently mix incompatible embeddings: queries only see vectors from the
encoder they were made with.

## Layout

```
src/hinow_vision/
├── index.py          ImageIndex — add, search, identify, search_regions, search_text
├── store.py          SQLite storage and exact cosine search
├── cli.py            the hinow-vision command
├── server.py         optional FastAPI app
├── types.py          Match, PersonMatch, Region, ImageRecord, Face
└── encoders/
    ├── base.py       encoder protocols and image helpers
    ├── clip.py       CLIP whole-image and text encoder
    ├── face.py       InsightFace face encoder
    └── region.py     open-vocabulary detection into per-object embeddings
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
HINOW_VISION_REAL_MODELS=1 pytest    # downloads weights on first run
```

## Licence

MIT
