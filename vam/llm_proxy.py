from __future__ import annotations

import asyncio
import os
import random
import re
import time
from typing import Any, Dict, List, Tuple

import httpx


# Upstream (api.openai-hub.net) is intermittently slow / returns 503 under load.
# Retry idempotent JSON forwards with exponential backoff to absorb transient
# failures before surfacing an error to callers.
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504, 524, 529}
MAX_RETRIES = 3
BACKOFF_BASE_SECONDS = 0.5
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse


DEFAULT_UPSTREAM_BASE_URL = "https://api.openai-hub.net/v1"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_EMBEDDING_MODEL = "gemini-embedding-2"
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


class EmbeddingPayloadError(RuntimeError):
    """Raised when an OpenAI-compatible embedding payload cannot be translated."""


_gemini_embedding_semaphore: asyncio.Semaphore | None = None
_gemini_embedding_semaphore_size: int | None = None
_gemini_embedding_pace_lock: asyncio.Lock | None = None
_gemini_embedding_next_start = 0.0


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = int(default)
    return max(int(minimum), value)


def _env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = float(default)
    return max(float(minimum), value)


def _gemini_embedding_max_concurrency() -> int:
    return _env_int("GEMINI_EMBEDDING_MAX_CONCURRENCY", 1, minimum=1)


def _gemini_embedding_min_interval_seconds() -> float:
    return _env_float("GEMINI_EMBEDDING_MIN_INTERVAL_S", 2.0)


def _get_gemini_embedding_semaphore() -> asyncio.Semaphore:
    global _gemini_embedding_semaphore, _gemini_embedding_semaphore_size
    size = _gemini_embedding_max_concurrency()
    if _gemini_embedding_semaphore is None or _gemini_embedding_semaphore_size != size:
        _gemini_embedding_semaphore = asyncio.Semaphore(size)
        _gemini_embedding_semaphore_size = size
    return _gemini_embedding_semaphore


def _get_gemini_embedding_pace_lock() -> asyncio.Lock:
    global _gemini_embedding_pace_lock
    if _gemini_embedding_pace_lock is None:
        _gemini_embedding_pace_lock = asyncio.Lock()
    return _gemini_embedding_pace_lock


async def _pace_gemini_embedding_request() -> None:
    """Space native Gemini requests across every local proxy caller."""
    global _gemini_embedding_next_start
    interval = _gemini_embedding_min_interval_seconds()
    async with _get_gemini_embedding_pace_lock():
        now = time.monotonic()
        delay = max(0.0, _gemini_embedding_next_start - now)
        if delay > 0.0:
            await asyncio.sleep(delay)
        _gemini_embedding_next_start = time.monotonic() + interval


def _google_retry_after_seconds(response: httpx.Response) -> float | None:
    header = str(response.headers.get("Retry-After") or "").strip()
    if header:
        try:
            return max(0.0, float(header))
        except ValueError:
            pass

    try:
        payload = response.json()
    except ValueError:
        return None
    error = payload.get("error") if isinstance(payload, dict) else None
    details = error.get("details") if isinstance(error, dict) else None
    if not isinstance(details, list):
        return None
    for detail in details:
        if not isinstance(detail, dict):
            continue
        value = str(detail.get("retryDelay") or "").strip()
        match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)s", value)
        if match:
            return max(0.0, float(match.group(1)))
    return None


def _google_error_summary(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return " ".join(response.text.split())[:500]
    error = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(error, dict):
        status = str(error.get("status") or "").strip()
        message = " ".join(str(error.get("message") or "").split())
        return " ".join(part for part in (status, message) if part)[:500]
    return " ".join(str(payload).split())[:500]


def _gemini_retry_delay_seconds(response: httpx.Response | None, attempt: int) -> float:
    base = _env_float("GEMINI_EMBEDDING_BACKOFF_BASE_S", 5.0)
    maximum = _env_float("GEMINI_EMBEDDING_BACKOFF_MAX_S", 60.0)
    exponential = min(maximum, base * (2 ** max(0, int(attempt))))
    server_delay = _google_retry_after_seconds(response) if response is not None else None
    delay = max(exponential, float(server_delay or 0.0))
    return delay + random.uniform(0.0, min(1.0, delay * 0.1))


def _upstream_base_url() -> str:
    return os.getenv("OPENAIHUB_BASE_URL", DEFAULT_UPSTREAM_BASE_URL).rstrip("/")


def _upstream_api_key() -> str:
    return os.getenv("OPENAIHUB_API_KEY") or os.getenv("OPENROUTER_API_KEY", "")


def _embedding_provider() -> str:
    provider = os.getenv("EMBEDDING_PROXY_PROVIDER", "openai_compatible").strip().lower()
    aliases = {
        "openai": "openai_compatible",
        "forward": "openai_compatible",
        "gemini": "google",
    }
    return aliases.get(provider, provider)


def _openrouter_embedding_base_url() -> str:
    # Do not fall back to OPENROUTER_BASE_URL: VAM commonly sets that variable
    # to this local proxy, which would create an embeddings forwarding loop.
    return os.getenv(
        "OPENROUTER_EMBEDDING_BASE_URL", DEFAULT_OPENROUTER_BASE_URL
    ).rstrip("/")


def _openrouter_embedding_api_key() -> str:
    return os.getenv("OPENROUTER_API_KEY", "")


def _openrouter_embedding_headers() -> Dict[str, str]:
    api_key = _openrouter_embedding_api_key()
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is missing; add it to .env when "
            "EMBEDDING_PROXY_PROVIDER=openrouter"
        )
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    http_referer = os.getenv("OPENROUTER_HTTP_REFERER", "http://localhost").strip()
    app_title = os.getenv("OPENROUTER_APP_TITLE", "Visual Agentic Memory").strip()
    if http_referer:
        headers["HTTP-Referer"] = http_referer
    if app_title:
        headers["X-Title"] = app_title
    return headers


def _gemini_api_key() -> str:
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")


def _gemini_base_url() -> str:
    return os.getenv("GEMINI_BASE_URL", DEFAULT_GEMINI_BASE_URL).rstrip("/")


def _gemini_headers() -> Dict[str, str]:
    api_key = _gemini_api_key()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing; add it to .env when "
            "EMBEDDING_PROXY_PROVIDER=google"
        )
    return {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }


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


def _normalize_openrouter_embeddings_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(payload)
    configured_model = os.getenv("OPENROUTER_EMBEDDING_MODEL", "").strip()
    if configured_model:
        normalized["model"] = configured_model
    if not str(normalized.get("model") or "").strip():
        raise EmbeddingPayloadError("embedding model is missing")
    # OpenRouter's embeddings schema supports input_type, dimensions, and
    # multimodal input objects, so preserve those fields unchanged.
    normalized.setdefault("encoding_format", "float")
    return normalized


def _gemini_embedding_model(payload: Dict[str, Any]) -> str:
    configured = os.getenv("GEMINI_EMBEDDING_MODEL", "").strip()
    requested = configured or str(payload.get("model") or DEFAULT_GEMINI_EMBEDDING_MODEL).strip()
    if requested.startswith("models/"):
        requested = requested[len("models/") :]
    if requested.startswith("google/"):
        requested = requested[len("google/") :]
    # OpenRouter previously exposed the preview alias, while the native Gemini
    # API now exposes the stable model without a provider prefix.
    if requested == "gemini-embedding-2-preview":
        requested = "gemini-embedding-2"
    if not requested:
        raise EmbeddingPayloadError("embedding model is missing")
    return requested


def _prefix_gemini_text(text: str, input_type: str) -> str:
    """Apply Gemini Embedding 2 retrieval instructions to text-only inputs."""
    value = str(text)
    normalized = input_type.strip().lower()
    lowered = value.lstrip().lower()
    if normalized == "search_query" and not lowered.startswith("task:"):
        return f"task: search result | query: {value}"
    if normalized == "search_document" and not lowered.startswith("title:"):
        return f"title: none | text: {value}"
    return value


def _image_url_to_inline_data(image_url: Any) -> Dict[str, Any]:
    if isinstance(image_url, dict):
        image_url = image_url.get("url")
    if not isinstance(image_url, str) or not image_url:
        raise EmbeddingPayloadError("image_url must contain a non-empty URL")
    if not image_url.startswith("data:"):
        raise EmbeddingPayloadError(
            "Google embedding proxy only accepts inline data: image URLs; "
            "remote image URLs must be downloaded and converted to a data URI first"
        )
    try:
        header, data = image_url.split(",", 1)
    except ValueError as exc:
        raise EmbeddingPayloadError("invalid image data URI") from exc
    metadata = header[len("data:") :]
    fields = metadata.split(";")
    mime_type = fields[0].strip().lower()
    if "base64" not in {field.strip().lower() for field in fields[1:]}:
        raise EmbeddingPayloadError("image data URI must use base64 encoding")
    if mime_type == "image/jpg":
        mime_type = "image/jpeg"
    if mime_type not in {"image/jpeg", "image/png"}:
        raise EmbeddingPayloadError(
            f"unsupported Gemini Embedding 2 image MIME type: {mime_type or '<missing>'}"
        )
    if not data:
        raise EmbeddingPayloadError("image data URI has no base64 payload")
    return {"inline_data": {"mime_type": mime_type, "data": data}}


def _openai_embedding_input_to_content(value: Any, *, input_type: str) -> Dict[str, Any]:
    if isinstance(value, str):
        return {"parts": [{"text": _prefix_gemini_text(value, input_type)}]}
    if not isinstance(value, dict):
        raise EmbeddingPayloadError(
            "embedding input items must be strings or OpenAI multimodal content objects"
        )

    content = value.get("content")
    if isinstance(content, str):
        return {"parts": [{"text": _prefix_gemini_text(content, input_type)}]}
    if content is None and isinstance(value.get("text"), str):
        return {"parts": [{"text": _prefix_gemini_text(value["text"], input_type)}]}
    if not isinstance(content, list) or not content:
        raise EmbeddingPayloadError("multimodal embedding input must contain a non-empty content list")

    parts: List[Dict[str, Any]] = []
    for part in content:
        if not isinstance(part, dict):
            raise EmbeddingPayloadError("multimodal content parts must be objects")
        part_type = str(part.get("type") or "").strip().lower()
        if part_type in {"text", "input_text"}:
            text = part.get("text")
            if not isinstance(text, str):
                raise EmbeddingPayloadError("text content part is missing text")
            parts.append({"text": _prefix_gemini_text(text, input_type)})
        elif part_type in {"image_url", "input_image"}:
            parts.append(_image_url_to_inline_data(part.get("image_url")))
        else:
            raise EmbeddingPayloadError(f"unsupported embedding content part type: {part_type!r}")
    return {"parts": parts}


def _build_gemini_embeddings_request(payload: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    model = _gemini_embedding_model(payload)
    raw_input = payload.get("input")
    if isinstance(raw_input, list):
        inputs = raw_input
    elif raw_input is None:
        raise EmbeddingPayloadError("embedding input is missing")
    else:
        inputs = [raw_input]
    if not inputs:
        raise EmbeddingPayloadError("embedding input must not be empty")

    input_type = str(payload.get("input_type") or "")
    config: Dict[str, Any] = {}
    dimensions = payload.get("dimensions")
    if dimensions is not None:
        try:
            output_dimensionality = int(dimensions)
        except (TypeError, ValueError) as exc:
            raise EmbeddingPayloadError("embedding dimensions must be an integer") from exc
        if not 128 <= output_dimensionality <= 3072:
            raise EmbeddingPayloadError(
                "Gemini Embedding 2 dimensions must be between 128 and 3072"
            )
        config["outputDimensionality"] = output_dimensionality

    requests = []
    for value in inputs:
        item: Dict[str, Any] = {
            "model": f"models/{model}",
            "content": _openai_embedding_input_to_content(value, input_type=input_type),
        }
        if config:
            item["embedContentConfig"] = dict(config)
        requests.append(item)
    return model, {"requests": requests}


def _gemini_embeddings_to_openai(
    raw: Dict[str, Any], *, requested_model: str, expected_count: int
) -> Dict[str, Any]:
    embeddings = raw.get("embeddings")
    if not isinstance(embeddings, list) or len(embeddings) != expected_count:
        raise RuntimeError(
            "unexpected Gemini embedding response: "
            f"expected {expected_count} embeddings, received "
            f"{len(embeddings) if isinstance(embeddings, list) else 'invalid data'}"
        )

    data = []
    for index, item in enumerate(embeddings):
        values = item.get("values") if isinstance(item, dict) else None
        if not isinstance(values, list):
            raise RuntimeError(f"Gemini embedding response item {index} has no values")
        data.append(
            {
                "object": "embedding",
                "index": index,
                "embedding": values,
            }
        )

    usage_metadata = raw.get("usageMetadata")
    if not isinstance(usage_metadata, dict):
        usage_metadata = {}
    prompt_tokens = int(usage_metadata.get("promptTokenCount") or 0)
    total_tokens = int(usage_metadata.get("totalTokenCount") or prompt_tokens)
    return {
        "object": "list",
        "data": data,
        "model": requested_model,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "total_tokens": total_tokens,
        },
    }


def _response_headers(response: httpx.Response) -> Dict[str, str]:
    return {
        key: value
        for key, value in response.headers.items()
        if key.lower() not in HOP_BY_HOP_HEADERS
    }


async def _forward_json(
    path: str,
    payload: Dict[str, Any],
    *,
    base_url: str | None = None,
    request_headers: Dict[str, str] | None = None,
) -> Response:
    url = f"{(base_url or _upstream_base_url()).rstrip('/')}/{path.lstrip('/')}"
    timeout = httpx.Timeout(240.0, connect=60.0)
    last_exc: Exception | None = None
    async with httpx.AsyncClient(timeout=timeout) as client:
        for attempt in range(MAX_RETRIES + 1):
            try:
                response = await client.post(
                    url,
                    headers=request_headers or _headers(),
                    json=payload,
                )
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


async def _forward_openrouter_embeddings(payload: Dict[str, Any]) -> Response:
    return await _forward_json(
        "embeddings",
        _normalize_openrouter_embeddings_payload(payload),
        base_url=_openrouter_embedding_base_url(),
        request_headers=_openrouter_embedding_headers(),
    )


async def _forward_google_embeddings(payload: Dict[str, Any]) -> Response:
    model, google_payload = _build_gemini_embeddings_request(payload)
    url = f"{_gemini_base_url()}/models/{model}:batchEmbedContents"
    timeout = httpx.Timeout(240.0, connect=60.0)
    last_exc: Exception | None = None
    max_retries = _env_int("GEMINI_EMBEDDING_MAX_RETRIES", 6)
    semaphore = _get_gemini_embedding_semaphore()
    async with semaphore:
        async with httpx.AsyncClient(timeout=timeout) as client:
            for attempt in range(max_retries + 1):
                await _pace_gemini_embedding_request()
                try:
                    response = await client.post(
                        url,
                        headers=_gemini_headers(),
                        json=google_payload,
                    )
                except (httpx.TransportError, httpx.TimeoutException) as exc:
                    last_exc = exc
                    if attempt >= max_retries:
                        raise
                    delay = _gemini_retry_delay_seconds(None, attempt)
                    print(
                        f"[EmbeddingProxy] transport_retry "
                        f"attempt={attempt + 1}/{max_retries + 1} "
                        f"delay={delay:.2f}s error={type(exc).__name__}: {exc}"
                    )
                    await asyncio.sleep(delay)
                    continue

                if response.status_code in RETRYABLE_STATUS and attempt < max_retries:
                    delay = _gemini_retry_delay_seconds(response, attempt)
                    print(
                        f"[EmbeddingProxy] upstream_retry status={response.status_code} "
                        f"attempt={attempt + 1}/{max_retries + 1} delay={delay:.2f}s "
                        f"detail={_google_error_summary(response)}"
                    )
                    await asyncio.sleep(delay)
                    continue
                if response.is_error:
                    print(
                        f"[EmbeddingProxy] upstream_failed status={response.status_code} "
                        f"attempts={attempt + 1} detail={_google_error_summary(response)}"
                    )
                    return Response(
                        content=response.content,
                        status_code=response.status_code,
                        headers=_response_headers(response),
                        media_type=response.headers.get("content-type", "application/json"),
                    )

                try:
                    raw = response.json()
                except ValueError as exc:
                    raise RuntimeError("Gemini embedding endpoint returned invalid JSON") from exc
                if not isinstance(raw, dict):
                    raise RuntimeError(f"unexpected Gemini embedding response: {raw}")
                translated = _gemini_embeddings_to_openai(
                    raw,
                    requested_model=model,
                    expected_count=len(google_payload["requests"]),
                )
                return JSONResponse(content=translated)

    raise last_exc if last_exc else RuntimeError("Gemini embedding request failed")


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
    provider = _embedding_provider()
    response = {
        "status": "ok",
        "upstream_base_url": _upstream_base_url(),
        "embedding_provider": provider,
    }
    if provider == "google":
        response["embedding_model"] = _gemini_embedding_model({})
        response["embedding_max_concurrency"] = str(_gemini_embedding_max_concurrency())
        response["embedding_min_interval_s"] = str(
            _gemini_embedding_min_interval_seconds()
        )
    elif provider == "openrouter":
        response["embedding_base_url"] = _openrouter_embedding_base_url()
        response["embedding_model"] = os.getenv(
            "OPENROUTER_EMBEDDING_MODEL", DEFAULT_GEMINI_EMBEDDING_MODEL
        )
    return response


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
    payload = await request.json()
    provider = _embedding_provider()
    input_value = payload.get("input") if isinstance(payload, dict) else None
    input_count = len(input_value) if isinstance(input_value, list) else int(input_value is not None)
    print(
        f"[EmbeddingProxy] provider={provider} "
        f"model={payload.get('model') if isinstance(payload, dict) else None} "
        f"inputs={input_count}"
    )
    if not isinstance(payload, dict):
        raise EmbeddingPayloadError("embedding request body must be a JSON object")
    if provider == "google":
        return await _forward_google_embeddings(payload)
    if provider == "openrouter":
        return await _forward_openrouter_embeddings(payload)
    if provider != "openai_compatible":
        raise RuntimeError(f"unsupported EMBEDDING_PROXY_PROVIDER: {provider}")
    payload = _normalize_embeddings_payload(payload)
    return await _forward_json("embeddings", payload)


@app.exception_handler(EmbeddingPayloadError)
async def embedding_payload_error_handler(
    _request: Request, exc: EmbeddingPayloadError
) -> JSONResponse:
    return JSONResponse(status_code=400, content={"error": str(exc)})


@app.exception_handler(RuntimeError)
async def runtime_error_handler(_request: Request, exc: RuntimeError) -> JSONResponse:
    return JSONResponse(status_code=500, content={"error": str(exc)})
