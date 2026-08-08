<p align="center">
  <a href="https://hinow.ai">
    <img src="https://hinow.ai/logo.svg" alt="HINOW AI" width="200" />
  </a>
</p>

<h1 align="center">HINOW AI Python SDK</h1>

<p align="center">
  <strong>Official Python SDK for the HINOW AI Inference API</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/hinow-ai/"><img src="https://img.shields.io/pypi/v/hinow-ai.svg" alt="PyPI version" /></a>
  <a href="https://pypi.org/project/hinow-ai/"><img src="https://img.shields.io/pypi/dm/hinow-ai.svg" alt="PyPI downloads" /></a>
  <a href="https://github.com/hinow-ai/sdk-python/blob/main/LICENSE"><img src="https://img.shields.io/pypi/l/hinow-ai.svg" alt="license" /></a>
  <a href="https://pypi.org/project/hinow-ai/"><img src="https://img.shields.io/pypi/pyversions/hinow-ai.svg" alt="python versions" /></a>
</p>

<p align="center">
  <a href="https://hinow.ai">Website</a> •
  <a href="https://docs.hinow.ai">Documentation</a> •
  <a href="https://platform.hinow.ai">Get API Key</a>
</p>

---

Access **100+ AI models** through a single unified API. Generate text, images, audio, video, and embeddings with simple API calls.

## Installation

```bash
pip install hinow-ai
```

Python 3.8 or newer. Depends on `httpx` and `pydantic`.

## Quick start

```python
import os
from hinow_ai import Hinow

client = Hinow(api_key=os.environ["HINOW_API_KEY"])

response = client.chat.completions.create(
    model="hinow/himax",
    messages=[{"role": "user", "content": "Explain what an embedding is, in one sentence."}],
    max_tokens=120,
)

print(response.choices[0].message.content)
```

Model ids carry a namespace: `hinow/himax`, `hinow/hinova`, `hinow/higenesis`.
Dropping the `hinow/` prefix returns a 404.

## What is in here

| | |
|---|---|
| `client.chat.completions` | Chat, streaming, function calling, JSON mode |
| `client.embeddings` | Vector embeddings |
| `client.images` / `audio` / `video` | Generation |
| `client.models` | Catalogue, pricing, capabilities |
| `client.tools` | Web search and website contact extraction |
| `client.files` | Upload documents |
| `client.vector_stores` | Searchable knowledge |
| `client.rag` | Semantic search over your documents |
| `client.beta.assistants` / `beta.threads` | Server-side agents |
| `client.get_balance()` | Account balance |

## Streaming

```python
for chunk in client.chat.completions.create(
    model="hinow/hinova",
    messages=[{"role": "user", "content": "Count to ten."}],
    stream=True,
):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

## Web search

Answers on the spot, US$ 0.005 per call. The shape depends on `type`: `news`
adds a date and a source, `places` gives coordinates and a phone, and
`autocomplete` fills `suggestions` instead of `results`.

```python
web = client.tools.search("HiNow API", country="br", lang="pt-br")
print(web["results"][0]["title"])

news = client.tools.search("AI", type="news")
print(news["results"][0]["date"])
```

Types: `search`, `news`, `images`, `videos`, `places`, `shopping`, `scholar`,
`patents`, `autocomplete`.

## Website contacts

Crawls sites for emails, phones and social profiles. This one runs as a job.

```python
job = client.tools.website_contacts_and_wait(
    ["https://example.com"],
    max_depth=1,
    on_poll=lambda j: print(j["status"]),
)

for contact in job["result"]["items"]:
    print(contact["type"], contact["value"], contact["sourceUrl"])
```

It raises if the job fails, so a returned job always carries a `result`. For
manual control, use `client.tools.website_contacts()` and poll
`client.tools.jobs.retrieve(job["job_id"])` — note the field is `job_id`, not
`id`. Repeating an identical run is served from cache and is not billed again.

## Agents

```python
import json

assistant = client.beta.assistants.create(
    model="hinow/hinova",
    instructions="You check order status. Always use the tool.",
    tools=[{
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Look up an order by its ID.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string", "description": 'e.g. "A-1001"'}},
                "required": ["order_id"],
            },
        },
    }],
)

thread = client.beta.threads.create()
client.beta.threads.messages.create(thread["id"], content="What is the status of order A-1001?")

run = client.beta.threads.runs.create_and_poll(thread["id"], assistant_id=assistant["id"])

# `requires_action` is not an error: it is the run handing control back to you.
if run["status"] == "requires_action":
    calls = run["required_action"]["submit_tool_outputs"]["tool_calls"]

    run = client.beta.threads.runs.submit_tool_outputs(
        thread["id"], run["id"],
        tool_outputs=[
            {"tool_call_id": call["id"], "output": json.dumps(look_up_order(call))}
            for call in calls
        ],
    )
    run = client.beta.threads.runs.poll(thread["id"], run["id"])

messages = client.beta.threads.messages.list(thread["id"], order="desc", limit=1)
print(messages["data"][0]["content"][0]["text"]["value"])
```

## Knowledge and search

```python
import time

file = client.files.create(b"Free shipping above R$ 200.", filename="policy.txt")

store = client.vector_stores.create(name="Policies")
attached = client.vector_stores.files.create(store["id"], file_id=file["id"])

# Indexing is asynchronous. Searching before it finishes returns nothing at
# all, with no error to tell you why.
while attached["status"] == "in_progress":
    time.sleep(1)
    attached = client.vector_stores.files.retrieve(store["id"], file["id"])

hits = client.rag.search("how much for free shipping?", rag_id=store["id"], top_k=2)
print(hits["results"][0]["text"])
```

The scoping parameter is `rag_id`. Passing `vector_store_id` raises no error and
quietly searches every document in the account instead of the store you meant.

## Errors

```python
from hinow_ai import AuthenticationError, RateLimitError, InsufficientBalanceError

try:
    client.chat.completions.create(...)
except RateLimitError:
    ...  # back off and retry
except AuthenticationError:
    ...  # the key is wrong or revoked
```

## Configuration

```python
client = Hinow(
    api_key=os.environ["HINOW_API_KEY"],  # or leave it out and set HINOW_API_KEY
    base_url="https://api.hinow.ai",      # or HINOW_BASE_URL
    timeout=120.0,
    max_retries=3,
)
```

## Upgrading from 1.x

`temperature`, `max_tokens`, `top_p` and `response_format` used to be nested
inside a `parameters` object before being sent. The API accepts that shape and
ignores it, so those options never took effect: asking for `max_tokens=10`
returned the full answer anyway.

They are now sent at the top level, as the API expects. Nothing in your code has
to change, but calls that quietly ignored a token limit will start honouring it.

Streaming chunks are also typed now: `chunk.choices[0].delta.content` instead of
`chunk.choices[0]["delta"]["content"]`.

## License

MIT
