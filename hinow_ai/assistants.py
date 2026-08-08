"""
Assistants, threads and runs — agent execution on the server.

The shape mirrors the OpenAI Assistants API, so an integration written against
it works here by changing the base URL. What HINOW adds is the model catalogue:
an assistant can run on ``hinow/himax`` and friends.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from .exceptions import HinowError
from ._utils import handle_error

if TYPE_CHECKING:
    from .client import Hinow

#: A run is done when it stops moving on its own.
SETTLED = ("completed", "failed", "cancelled", "expired", "incomplete")
#: …or when it stops to ask you for something.
WAITING = ("requires_action",)


def _check(response):
    # Any 2xx is fine: creating returns 201 and accepting a job returns 202.
    if not 200 <= response.status_code < 300:
        handle_error(response)
    return response.json()


def _clean(fields: dict) -> dict:
    return {k: v for k, v in fields.items() if v is not None}


class Assistants:
    def __init__(self, client: "Hinow"):
        self._client = client

    def create(
        self,
        *,
        model: str,
        name: Optional[str] = None,
        description: Optional[str] = None,
        instructions: Optional[str] = None,
        tools: Optional[List[dict]] = None,
        tool_resources: Optional[dict] = None,
        metadata: Optional[dict] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> Dict[str, Any]:
        payload = _clean(
            {
                "model": model,
                "name": name,
                "description": description,
                "instructions": instructions,
                "tools": tools,
                "tool_resources": tool_resources,
                "metadata": metadata,
                "temperature": temperature,
                "top_p": top_p,
            }
        )
        return _check(self._client._client.post("/v1/assistants", json=payload))

    def list(self, *, limit: Optional[int] = None, order: Optional[str] = None) -> Dict[str, Any]:
        return _check(
            self._client._client.get("/v1/assistants", params=_clean({"limit": limit, "order": order}))
        )

    def retrieve(self, assistant_id: str) -> Dict[str, Any]:
        return _check(self._client._client.get(f"/v1/assistants/{assistant_id}"))

    def update(self, assistant_id: str, **fields) -> Dict[str, Any]:
        return _check(
            self._client._client.post(f"/v1/assistants/{assistant_id}", json=_clean(fields))
        )

    def delete(self, assistant_id: str) -> Dict[str, Any]:
        return _check(self._client._client.delete(f"/v1/assistants/{assistant_id}"))


class Messages:
    def __init__(self, client: "Hinow"):
        self._client = client

    def create(
        self, thread_id: str, *, role: str = "user", content: Any, **fields
    ) -> Dict[str, Any]:
        payload = {"role": role, "content": content, **_clean(fields)}
        return _check(self._client._client.post(f"/v1/threads/{thread_id}/messages", json=payload))

    def list(
        self, thread_id: str, *, limit: Optional[int] = None, order: Optional[str] = None
    ) -> Dict[str, Any]:
        return _check(
            self._client._client.get(
                f"/v1/threads/{thread_id}/messages", params=_clean({"limit": limit, "order": order})
            )
        )

    def retrieve(self, thread_id: str, message_id: str) -> Dict[str, Any]:
        return _check(self._client._client.get(f"/v1/threads/{thread_id}/messages/{message_id}"))

    def delete(self, thread_id: str, message_id: str) -> Dict[str, Any]:
        return _check(self._client._client.delete(f"/v1/threads/{thread_id}/messages/{message_id}"))


class RunSteps:
    def __init__(self, client: "Hinow"):
        self._client = client

    def list(self, thread_id: str, run_id: str, *, limit: Optional[int] = None) -> Dict[str, Any]:
        return _check(
            self._client._client.get(
                f"/v1/threads/{thread_id}/runs/{run_id}/steps", params=_clean({"limit": limit})
            )
        )

    def retrieve(self, thread_id: str, run_id: str, step_id: str) -> Dict[str, Any]:
        return _check(
            self._client._client.get(f"/v1/threads/{thread_id}/runs/{run_id}/steps/{step_id}")
        )


class Runs:
    def __init__(self, client: "Hinow"):
        self._client = client
        self.steps = RunSteps(client)

    def create(self, thread_id: str, *, assistant_id: str, **fields) -> Dict[str, Any]:
        payload = {"assistant_id": assistant_id, **_clean(fields)}
        return _check(self._client._client.post(f"/v1/threads/{thread_id}/runs", json=payload))

    def list(self, thread_id: str, *, limit: Optional[int] = None) -> Dict[str, Any]:
        return _check(
            self._client._client.get(
                f"/v1/threads/{thread_id}/runs", params=_clean({"limit": limit})
            )
        )

    def retrieve(self, thread_id: str, run_id: str) -> Dict[str, Any]:
        return _check(self._client._client.get(f"/v1/threads/{thread_id}/runs/{run_id}"))

    def cancel(self, thread_id: str, run_id: str) -> Dict[str, Any]:
        return _check(self._client._client.post(f"/v1/threads/{thread_id}/runs/{run_id}/cancel"))

    def submit_tool_outputs(
        self, thread_id: str, run_id: str, *, tool_outputs: List[dict]
    ) -> Dict[str, Any]:
        """Hand back the results of the functions the run asked you to execute."""
        return _check(
            self._client._client.post(
                f"/v1/threads/{thread_id}/runs/{run_id}/submit_tool_outputs",
                json={"tool_outputs": tool_outputs},
            )
        )

    def poll(
        self,
        thread_id: str,
        run_id: str,
        *,
        timeout: float = 300.0,
        poll_interval: float = 1.0,
        on_poll: Optional[Callable[[dict], None]] = None,
    ) -> Dict[str, Any]:
        """
        Wait until the run finishes or stops to ask for tool outputs.

        Returning on ``requires_action`` is deliberate: that is not an error, it
        is the run handing control back to you. Read ``required_action``, call
        ``submit_tool_outputs`` and poll again.
        """
        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:
            run = self.retrieve(thread_id, run_id)
            if on_poll is not None:
                on_poll(run)
            if run.get("status") in SETTLED or run.get("status") in WAITING:
                return run
            time.sleep(poll_interval)

        raise HinowError(f"Run {run_id} did not settle within {timeout}s")

    def create_and_poll(self, thread_id: str, *, assistant_id: str, **fields) -> Dict[str, Any]:
        """Start a run and wait for it."""
        poll_kwargs = {
            k: fields.pop(k) for k in ("timeout", "poll_interval", "on_poll") if k in fields
        }
        run = self.create(thread_id, assistant_id=assistant_id, **fields)
        if run.get("status") in SETTLED or run.get("status") in WAITING:
            return run
        return self.poll(thread_id, run["id"], **poll_kwargs)


class Threads:
    def __init__(self, client: "Hinow"):
        self._client = client
        self.messages = Messages(client)
        self.runs = Runs(client)

    def create(self, *, messages: Optional[List[dict]] = None, **fields) -> Dict[str, Any]:
        payload = _clean({"messages": messages, **fields})
        return _check(self._client._client.post("/v1/threads", json=payload))

    def list(self, *, limit: Optional[int] = None) -> Dict[str, Any]:
        return _check(self._client._client.get("/v1/threads", params=_clean({"limit": limit})))

    def retrieve(self, thread_id: str) -> Dict[str, Any]:
        return _check(self._client._client.get(f"/v1/threads/{thread_id}"))

    def update(self, thread_id: str, **fields) -> Dict[str, Any]:
        return _check(self._client._client.post(f"/v1/threads/{thread_id}", json=_clean(fields)))

    def delete(self, thread_id: str) -> Dict[str, Any]:
        return _check(self._client._client.delete(f"/v1/threads/{thread_id}"))

    def create_and_run(self, *, assistant_id: str, **fields) -> Dict[str, Any]:
        """Create the thread and start a run on it in a single call."""
        payload = {"assistant_id": assistant_id, **_clean(fields)}
        return _check(self._client._client.post("/v1/threads/runs", json=payload))


class Beta:
    """Agent execution, namespaced to match the OpenAI SDK."""

    def __init__(self, client: "Hinow"):
        self.assistants = Assistants(client)
        self.threads = Threads(client)
