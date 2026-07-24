from __future__ import annotations

import asyncio
import os
from typing import Any, Dict

import httpx


# Upstream (api.openai-hub.net) is intermittently slow / returns 503 under load.
# Retry idempotent JSON forwards with exponential backoff to absorb transient
# failures before surfacing an error to callers.
RETRYABLE_STATUS = {500, 502, 503, 504, 429}
MAX_RETRIES = 3
BACKOFF_BASE_SECONDS = 0.5
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse


DEFAULT_UPSTREAM_BASE_URL = "https://api.openai-hub.net/v1"
HOP_BY_HOP_HEADERS = {
    "connection",
    "content-encoding",
    "content-length",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}

app = FastAPI(title="VAM Local LLM Proxy", version="0.1.0")


def _upstream_base_url() -> str:
    return os.getenv("OPENAIHUB_BASE_URL", DEFAULT_UPSTREAM_BASE_URL).rstrip("/")


def _upstream_api_key() -> str:
    return os.getenv("OPENAIHUB_API_KEY") or os.getenv("OPENROUTER_API_KEY", "")


def _headers() -> Dict[str, str]:
    api_key = _upstream_api_key()
    if not api_key:
        raise RuntimeError("OPENAIHUB_API_KEY or OPENROUTER_API_KEY is missing")
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


def _normalize_content_part(part: Dict[str, Any]) -> Dict[str, Any]:
    part_type = part.get("type")
    if part_type == "image_url":
        image_url = part.get("image_url")
        if isinstance(image_url, dict):
            url = image_url.get("url")
        else:
            url = image_url
        return {"type": "image_url", "image_url": {"url": url}}
    if part_type == "video_url":
        video_url = part.get("video_url")
        if isinstance(video_url, dict):
            url = video_url.get("url")
        else:
            url = video_url
        return {"type": "video_url", "video_url": {"url": url}}
    return part


def _normalize_chat_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(payload)
    messages = []
    for message in payload.get("messages") or []:
        if not isinstance(message, dict):
            messages.append(message)
            continue
        new_message = dict(message)
        content = message.get("content")
        if isinstance(content, list):
            new_message["content"] = [
                _normalize_content_part(part) if isinstance(part, dict) else part
                for part in content
            ]
        messages.append(new_message)
    normalized["messages"] = messages
    return normalized


def _normalize_embeddings_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(payload)
    normalized.pop("input_type", None)
    return normalized


def _response_headers(response: httpx.Response) -> Dict[str, str]:
    return {
        key: value
        for key, value in response.headers.items()
        if key.lower() not in HOP_BY_HOP_HEADERS
    }


async def _forward_json(path: str, payload: Dict[str, Any]) -> Response:
    url = f"{_upstream_base_url()}/{path.lstrip('/')}"
    timeout = httpx.Timeout(240.0, connect=60.0)
    last_exc: Exception | None = None
    async with httpx.AsyncClient(timeout=timeout) as client:
        for attempt in range(MAX_RETRIES + 1):
            try:
                response = await client.post(url, headers=_headers(), json=payload)
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_exc = exc
                if attempt >= MAX_RETRIES:
                    raise
                await asyncio.sleep(BACKOFF_BASE_SECONDS * (2 ** attempt))
                continue

            if response.status_code in RETRYABLE_STATUS and attempt < MAX_RETRIES:
                await asyncio.sleep(BACKOFF_BASE_SECONDS * (2 ** attempt))
                continue

            return Response(
                content=response.content,
                status_code=response.status_code,
                headers=_response_headers(response),
                media_type=response.headers.get("content-type"),
            )

    # Unreachable in practice: the loop either returns or raises above.
    raise last_exc if last_exc else RuntimeError("upstream request failed")


async def _forward_stream(path: str, payload: Dict[str, Any]) -> StreamingResponse:
    url = f"{_upstream_base_url()}/{path.lstrip('/')}"
    timeout = httpx.Timeout(None, connect=60.0)
    client = httpx.AsyncClient(timeout=timeout)
    request = client.build_request("POST", url, headers=_headers(), json=payload)
    response = await client.send(request, stream=True)

    async def iterator():
        try:
            async for chunk in response.aiter_bytes():
                yield chunk
        finally:
            await response.aclose()
            await client.aclose()

    return StreamingResponse(
        iterator(),
        status_code=response.status_code,
        headers=_response_headers(response),
        media_type=response.headers.get("content-type", "text/event-stream"),
    )


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok", "upstream_base_url": _upstream_base_url()}


@app.post("/v1/chat/completions")
@app.post("/chat/completions")
async def chat_completions(request: Request) -> Response:
    payload = _normalize_chat_payload(await request.json())
    if payload.get("stream"):
        return await _forward_stream("chat/completions", payload)
    return await _forward_json("chat/completions", payload)


@app.post("/v1/embeddings")
@app.post("/embeddings")
async def embeddings(request: Request) -> Response:
    payload = _normalize_embeddings_payload(await request.json())
    print("MODEL:", payload.get("model"))
    print("INPUT:", str(payload.get("input"))[:500])
    return await _forward_json("embeddings", payload)


@app.exception_handler(RuntimeError)
async def runtime_error_handler(_request: Request, exc: RuntimeError) -> JSONResponse:
    return JSONResponse(status_code=500, content={"error": str(exc)})
