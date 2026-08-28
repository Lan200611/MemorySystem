from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Union


PathLike = Union[str, os.PathLike[str]]
_DATA_URI_RE = re.compile(r"^data:([^;,]+)?(?:;[^,]*)?,", re.IGNORECASE)
_EMBEDDING_VECTOR_KEYS = {
    "emb",
    "emb_b16",
    "embedding",
    "embeddings",
    "embedding_vector",
    "embedding_vectors",
    "image_emb",
    "image_embedding",
    "img_emb",
    "img_emb_b16",
    "query_emb",
    "query_embedding",
    "text_emb",
    "text_embedding",
}


def _is_embedding_vector_key(key: Any) -> bool:
    normalized = str(key).strip().lower()
    return (
        normalized in _EMBEDDING_VECTOR_KEYS
        or normalized.endswith("_emb")
        or normalized.endswith("_emb_b16")
        or normalized.endswith("_embedding")
        or normalized.endswith("_embedding_vector")
        or normalized.endswith("_embedding_vectors")
    )


def _json_safe(value: Any) -> Any:
    """Return an event payload that is readable and safe to put in a log."""
    if isinstance(value, Mapping):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
            if not _is_embedding_vector_key(key)
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, str):
        match = _DATA_URI_RE.match(value)
        if match:
            media_type = match.group(1) or "unknown"
            return f"[omitted data URI: {media_type}, {len(value)} characters]"
        return value
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)


def _indent_block(value: str) -> str:
    lines = str(value).splitlines() or [""]
    return "\n".join(f"    {line}" for line in lines)


def _event_text(event: Mapping[str, Any]) -> str:
    for key in ("text", "content", "message", "thought", "query"):
        value = event.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    result = event.get("result")
    if isinstance(result, Mapping):
        answer = result.get("answer")
        if isinstance(answer, str) and answer.strip():
            return answer.strip()
    return ""


def _final_answer(events: Iterable[Mapping[str, Any]]) -> str:
    for event in reversed(list(events)):
        if str(event.get("type") or "") == "final":
            return _event_text(event)
    return ""


def render_event_stream_markdown(
    events: Iterable[Mapping[str, Any]],
    *,
    request: str = "",
    title: str = "VAM Event Stream",
    created_at: Optional[datetime] = None,
) -> str:
    """Render streamed agent events as a human-readable Markdown document."""
    event_list: List[Dict[str, Any]] = [dict(event) for event in events]
    generated_at = created_at or datetime.now(timezone.utc)
    if generated_at.tzinfo is None:
        generated_at = generated_at.replace(tzinfo=timezone.utc)

    lines = [
        f"# {str(title).strip() or 'VAM Event Stream'}",
        "",
        f"- Generated: `{generated_at.isoformat()}`",
        f"- Events: `{len(event_list)}`",
    ]

    clean_request = str(request or "").strip()
    if clean_request:
        lines.extend(["", "## Request", "", clean_request])

    answer = _final_answer(event_list)
    if answer:
        lines.extend(["", "## Final Answer", "", answer])

    lines.extend(["", "## Event Stream", ""])
    if not event_list:
        lines.append("_No events were recorded._")
    for index, event in enumerate(event_list, start=1):
        event_type = str(event.get("type") or "unknown")
        lines.extend([f"### {index}. `{event_type}`", ""])

        if event_type == "tool_use":
            tool = str(event.get("tool") or "unknown")
            lines.extend([f"Tool: `{tool}`", ""])
        elif event_type == "tool_result":
            tool = str(event.get("tool") or "unknown")
            lines.extend([f"Tool result: `{tool}`", ""])

        event_text = _event_text(event)
        if event_text:
            lines.extend([event_text, ""])

        safe_event = _json_safe(event)
        raw_json = json.dumps(safe_event, ensure_ascii=False, indent=2, sort_keys=True)
        lines.extend(
            [
                "<details>",
                "<summary>Raw event data</summary>",
                "",
                _indent_block(raw_json),
                "",
                "</details>",
                "",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"


def _resolve_output_path(destination: PathLike, *, created_at: datetime) -> Path:
    path = Path(destination).expanduser()
    if path.suffix.lower() == ".md":
        return path
    timestamp = created_at.strftime("%Y%m%d-%H%M%S-%f")
    return path / f"event-stream-{timestamp}.md"


def save_event_stream_markdown(
    events: Iterable[Mapping[str, Any]],
    *,
    destination: PathLike = "data/event_streams",
    request: str = "",
    title: str = "VAM Event Stream",
    created_at: Optional[datetime] = None,
) -> Path:
    """Atomically save an event stream to a .md file and return its path."""
    generated_at = created_at or datetime.now(timezone.utc)
    if generated_at.tzinfo is None:
        generated_at = generated_at.replace(tzinfo=timezone.utc)
    output_path = _resolve_output_path(destination, created_at=generated_at)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    markdown = render_event_stream_markdown(
        events,
        request=request,
        title=title,
        created_at=generated_at,
    )

    temp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=str(output_path.parent),
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            handle.write(markdown)
            handle.flush()
            os.fsync(handle.fileno())
            temp_path = Path(handle.name)
        os.replace(temp_path, output_path)
    except Exception:
        if temp_path is not None:
            try:
                temp_path.unlink()
            except OSError:
                pass
        raise
    return output_path
