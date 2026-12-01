"""A resumable Responses API transport; only the controller receives the API key."""
import json
import os
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .common import digest, freeze, read, write


class TransportError(BaseException):
    """Provider errors must not be mistaken for invalid candidate code by upstream loops."""


def complete(cfg, folder, messages, purpose, token_cap):
    payload = {
        "model": cfg["model"],
        "reasoning": {"effort": cfg["effort"]},
        "input": messages,
        "max_output_tokens": token_cap,
        "service_tier": "default",
        "store": False,
    }
    endpoint = cfg["base_url"].rstrip("/") + "/responses"
    freeze(folder / "request.json", {"endpoint": endpoint, "purpose": purpose, "payload": payload})
    saved = folder / "response.json"
    if saved.exists():
        return read(saved)
    if (folder / "sending.json").exists():
        raise TransportError(
            f"Previous submission has no recorded reply. Review {folder} before explicitly retrying it."
        )
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise TransportError("Set OPENAI_API_KEY in the controller environment.")
    started = time.time()
    binding = digest([str(folder), endpoint, payload])
    req = Request(
        endpoint,
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + key,
            "Idempotency-Key": binding,
        },
    )
    write(folder / "sending.json", {"started": started, "idempotency": binding})
    try:
        with urlopen(req, timeout=900) as response:
            result = json.load(response)
    except HTTPError as exc:
        if exc.code in (400, 401, 403, 404, 422, 429):
            (folder / "sending.json").unlink()
        raise TransportError(f"Provider HTTP {exc.code}. Request record: {folder}") from exc
    except (OSError, ValueError) as exc:
        raise TransportError(
            f"Could not confirm the API reply for {folder}: {type(exc).__name__}"
        ) from exc
    parts = [
        c["text"]
        for item in result.get("output", [])
        for c in item.get("content", [])
        if c.get("type") == "output_text" and isinstance(c.get("text"), str)
    ]
    if result.get("status") not in ("completed", "incomplete"):
        raise TransportError(f"Unexpected response status for {folder}: {result.get('status')}")
    receipt = {
        "text": "".join(parts),
        "id": result.get("id"),
        "usage": result.get("usage", {}),
        "status": result["status"],
        "seconds": time.time() - started,
        "key": binding,
        "purpose": purpose,
    }
    write(saved, receipt)
    return receipt
