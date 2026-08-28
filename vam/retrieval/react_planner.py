from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import os
import time
from typing import Annotated, Any, AsyncGenerator, Dict, List, Literal, Optional, Protocol, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator

from vam import prompts
from vam.config import get_settings
from vam.llm.openrouter import OpenRouterClient, chat_response_metadata


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Candidate(StrictModel):
    """A source-local retrieval candidate, never a final factual decision."""

    candidate_id: str = Field(..., min_length=1)
    source: str = Field(..., min_length=1)
    start_sec: float
    end_sec: float
    retrieval_score: Optional[float] = None
    query: str = Field(..., min_length=1)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_interval(self) -> "Candidate":
        if self.end_sec < self.start_sec:
            raise ValueError("candidate end_sec must be >= start_sec")
        return self


class VisualObservation(StrictModel):
    """What the inspector saw under one explicit sampling configuration."""

    observation_id: str = Field(..., min_length=1)
    candidate_id: str = Field(..., min_length=1)
    verdict: Literal["support", "contradict", "uncertain"]
    description: str = Field(..., min_length=1)
    observed_intervals: List[Tuple[float, float]] = Field(default_factory=list)
    sampling: Dict[str, Any] = Field(default_factory=dict)
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    raw_model_text: str = ""

    @field_validator("description")
    @classmethod
    def _normalize_description(cls, value: str) -> str:
        text = " ".join(str(value or "").split()).strip()
        if not text:
            raise ValueError("observation description must not be empty")
        return text

    @model_validator(mode="after")
    def _validate_intervals(self) -> "VisualObservation":
        if any(end < start for start, end in self.observed_intervals):
            raise ValueError("observation interval end must be >= start")
        return self


class EvidenceState(StrictModel):
    question: str = Field(..., min_length=1)
    candidates: Dict[str, Candidate] = Field(default_factory=dict)
    observations: List[VisualObservation] = Field(default_factory=list)
    action_history: List[Dict[str, Any]] = Field(default_factory=list)
    remaining_budget: Dict[str, int] = Field(default_factory=dict)
    source_rankings: Dict[str, List[List[str]]] = Field(default_factory=dict)
    timeline: Dict[str, Any] = Field(default_factory=dict)


class SamplingSpec(StrictModel):
    before_sec: float = Field(2.0, ge=0.0, le=3600.0)
    after_sec: float = Field(2.0, ge=0.0, le=3600.0)
    fps: float = Field(1.0, gt=0.0, le=30.0)
    max_frames: int = Field(12, ge=1, le=32)


class TimeFilter(StrictModel):
    start_sec: float = 0.0
    end_sec: Optional[float] = None
    time_mode: Literal["relative", "absolute", "auto"] = "auto"

    @model_validator(mode="after")
    def _validate_bounds(self) -> "TimeFilter":
        if self.end_sec is not None and self.end_sec < self.start_sec:
            raise ValueError("end_sec must be >= start_sec")
        return self


class EmbeddingSearchAction(StrictModel):
    name: Literal["embedding_search"]
    query: str = Field(..., min_length=1)
    source: Literal["frame"] = "frame"
    top_k: int = Field(10, ge=1, le=200)
    time_filter: Optional[TimeFilter] = None
    purpose: str = Field(..., min_length=1)


class VisualInspectAction(StrictModel):
    name: Literal["visual_inspect"]
    candidate_ids: List[str] = Field(..., min_length=1, max_length=20)
    query: str = Field(..., min_length=1)
    sampling: SamplingSpec = Field(default_factory=SamplingSpec)
    purpose: str = Field(..., min_length=1)


class MemorySearchAction(StrictModel):
    name: Literal["memory_search"]
    query: str = Field(..., min_length=1)
    source: Literal["event", "summary"]
    top_k: int = Field(10, ge=1, le=100)
    time_filter: Optional[TimeFilter] = None
    summary_filter: Optional[Dict[str, Any]] = None
    purpose: str = Field(..., min_length=1)


class ExpandIntervalAction(StrictModel):
    name: Literal["expand_interval"]
    candidate_ids: List[str] = Field(..., min_length=1, max_length=20)
    before_sec: float = Field(5.0, ge=0.0, le=3600.0)
    after_sec: float = Field(5.0, ge=0.0, le=3600.0)
    purpose: str = Field(..., min_length=1)


class ScanTimelineAction(StrictModel):
    name: Literal["scan_timeline"]
    query: str = Field(..., min_length=1)
    start_sec: float = Field(0.0, ge=0.0)
    end_sec: float = Field(..., gt=0.0)
    window_sec: float = Field(15.0, gt=0.0, le=3600.0)
    stride_sec: Optional[float] = Field(None, gt=0.0, le=3600.0)
    max_windows: int = Field(20, ge=1, le=50)
    time_mode: Literal["relative", "absolute"] = "relative"
    purpose: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_scan_bounds(self) -> "ScanTimelineAction":
        if self.end_sec <= self.start_sec:
            raise ValueError("scan_timeline end_sec must be greater than start_sec")
        return self


class CompareCandidatesAction(StrictModel):
    name: Literal["compare_candidates"]
    candidate_ids: List[str] = Field(..., min_length=2, max_length=8)
    query: str = Field(..., min_length=1)
    sampling: SamplingSpec = Field(default_factory=SamplingSpec)
    purpose: str = Field(..., min_length=1)


class AnswerAction(StrictModel):
    name: Literal["answer"]
    answer: str = Field(..., min_length=1)
    evidence_candidate_ids: List[str] = Field(default_factory=list)
    evidence_intervals: List[Tuple[float, float]] = Field(default_factory=list)
    reason: str = Field(..., min_length=1)
    insufficient_evidence: bool = False

    @model_validator(mode="after")
    def _validate_intervals(self) -> "AnswerAction":
        if any(end < start for start, end in self.evidence_intervals):
            raise ValueError("evidence interval end must be >= start")
        return self


PlannerAction = Annotated[
    Union[
        EmbeddingSearchAction,
        VisualInspectAction,
        MemorySearchAction,
        ExpandIntervalAction,
        ScanTimelineAction,
        CompareCandidatesAction,
        AnswerAction,
    ],
    Field(discriminator="name"),
]
_ACTION_ADAPTER = TypeAdapter(PlannerAction)


DEFAULT_ACTION_BUDGETS: Dict[str, int] = {
    "embedding_search": 4,
    "visual_inspect": 6,
    "memory_search": 4,
    "expand_interval": 3,
    "scan_timeline": 2,
    "compare_candidates": 2,
    "answer": 1,
}


class Planner(Protocol):
    async def next_action(self, compact_state: Dict[str, Any]) -> Union[PlannerAction, Dict[str, Any]]:
        ...


class PlannerRequestError(RuntimeError):
    """The planner model could not be reached or did not complete a request."""


class PlannerOutputError(ValueError):
    """The planner responded, but no valid action could be parsed."""


def _normalize_action_payload(raw: Dict[str, Any]) -> Dict[str, Any]:
    payload = dict(raw)
    if "name" not in payload and "action" in payload:
        payload["name"] = payload.pop("action")
    name = str(payload.get("name") or "").strip()
    thought = " ".join(str(payload.pop("thought", "") or "").split()).strip()
    if name == "answer":
        if "answer" not in payload and "response" in payload:
            payload["answer"] = payload.pop("response")
        payload.setdefault("reason", thought or "Planner concluded from the cited visual evidence.")
        payload.setdefault("evidence_candidate_ids", [])
        payload.setdefault("evidence_intervals", [])
        payload.setdefault("insufficient_evidence", not bool(payload.get("evidence_candidate_ids")))
        payload.pop("best_ref", None)
    elif name:
        payload.setdefault("purpose", thought or f"Execute {name} to gather more evidence.")
    return payload


def parse_planner_action(raw: Any) -> PlannerAction:
    if isinstance(raw, BaseModel):
        raw = raw.model_dump(exclude_none=True)
    if not isinstance(raw, dict):
        raise ValueError("planner action must be a JSON object")
    return _ACTION_ADAPTER.validate_python(_normalize_action_payload(raw))


def _strip_json_fence(raw: str) -> str:
    text = str(raw or "").strip()
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return text.strip()


def parse_planner_text(raw: str) -> PlannerAction:
    """Accept a JSON action with optional fences or short surrounding prose."""
    text = _strip_json_fence(raw)
    try:
        return parse_planner_action(json.loads(text))
    except Exception as direct_error:
        decoder = json.JSONDecoder()
        for index, character in enumerate(text):
            if character != "{":
                continue
            try:
                payload, _ = decoder.raw_decode(text[index:])
                return parse_planner_action(payload)
            except Exception:
                continue
        raise PlannerOutputError(f"planner output contains no valid action: {direct_error}") from direct_error


def _request_error_detail(exc: Exception) -> str:
    cfg = get_settings()
    base_url = str(cfg.openrouter_base_url or "").strip()
    detail = f"{type(exc).__name__}: {exc}"
    if base_url.startswith("http://127.0.0.1") or base_url.startswith("http://localhost"):
        detail += f"; local LLM proxy at {base_url} is unavailable—start `vam-llm-proxy` or change OPENROUTER_BASE_URL"
    return detail


class LLMReActPlanner:
    def __init__(self, client: Optional[OpenRouterClient] = None) -> None:
        cfg = get_settings()
        self.client = client or OpenRouterClient(model_id=cfg.openrouter_model_id_main or cfg.openrouter_model_id)
        self.initial_max_tokens = max(64, int(cfg.llm_planner_max_tokens))
        self.retry_max_tokens = max(self.initial_max_tokens, int(cfg.llm_planner_retry_max_tokens))
        reasoning_effort = str(cfg.llm_reasoning_effort or "").strip()
        self.extra_params = {"reasoning_effort": reasoning_effort} if reasoning_effort else None
        self.last_response_metadata: Dict[str, Any] = {"attempts": []}

    async def next_action(self, compact_state: Dict[str, Any]) -> PlannerAction:
        # Clear diagnostics before every planner turn so a transport failure cannot
        # accidentally report metadata from the preceding turn.
        self.last_response_metadata = {"attempts": []}
        messages = [
            {"role": "system", "content": prompts.react_planner_system()},
            {
                "role": "user",
                "content": prompts.react_planner_user(compact_state=compact_state),
            },
        ]
        try:
            text, raw = await self.client.chat(
                messages,
                temperature=0.0,
                max_tokens=self.initial_max_tokens,
                extra_params=self.extra_params,
            )
        except Exception as exc:
            raise PlannerRequestError(_request_error_detail(exc)) from exc
        first_metadata = chat_response_metadata(
            raw,
            requested_max_tokens=self.initial_max_tokens,
            text=text,
        )
        self.last_response_metadata = {"attempts": [first_metadata], "selected_attempt": 1}
        try:
            return parse_planner_text(text or "")
        except PlannerOutputError as first_error:
            retry_messages = [
                *messages,
                {"role": "assistant", "content": text or ""},
                {
                    "role": "user",
                    "content": "Return exactly one valid JSON action matching the schema. Do not use markdown fences.",
                },
            ]
            try:
                retry_text, retry_raw = await self.client.chat(
                    retry_messages,
                    temperature=0.0,
                    max_tokens=self.retry_max_tokens,
                    extra_params=self.extra_params,
                )
            except Exception as exc:
                raise PlannerRequestError(_request_error_detail(exc)) from exc
            retry_metadata = chat_response_metadata(
                retry_raw,
                requested_max_tokens=self.retry_max_tokens,
                text=retry_text,
            )
            self.last_response_metadata = {
                "attempts": [first_metadata, retry_metadata],
                "selected_attempt": 2,
            }
            try:
                return parse_planner_text(retry_text or "")
            except PlannerOutputError as retry_error:
                first_preview = " ".join(str(text or "").split())[:800]
                retry_preview = " ".join(str(retry_text or "").split())[:800]
                raise PlannerOutputError(
                    f"invalid planner output after retry; first={first_preview!r}; "
                    f"retry={retry_preview!r}; metadata={self.last_response_metadata}; error={retry_error}"
                ) from first_error


def _action_fingerprint(action: PlannerAction) -> str:
    payload = action.model_dump(mode="json", exclude_none=True)
    payload.pop("purpose", None)
    return hashlib.sha1(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _candidate_refs(action: PlannerAction) -> List[str]:
    if isinstance(action, (VisualInspectAction, ExpandIntervalAction, CompareCandidatesAction)):
        return list(dict.fromkeys(action.candidate_ids))
    if isinstance(action, AnswerAction):
        return list(dict.fromkeys(action.evidence_candidate_ids))
    return []


def validate_action(action: PlannerAction, state: EvidenceState, *, fingerprints: Optional[set[str]] = None) -> None:
    remaining = int(state.remaining_budget.get(action.name, 0))
    if remaining <= 0:
        raise ValueError(f"action budget exhausted: {action.name}")
    if fingerprints is not None and _action_fingerprint(action) in fingerprints:
        raise ValueError(f"repeated action without progress: {action.name}")

    missing = [candidate_id for candidate_id in _candidate_refs(action) if candidate_id not in state.candidates]
    if missing:
        raise ValueError(f"unknown candidate_id(s): {', '.join(missing)}")

    if isinstance(action, AnswerAction):
        if action.insufficient_evidence:
            if action.evidence_candidate_ids or action.evidence_intervals:
                raise ValueError("insufficient-evidence answer must not cite unsupported evidence")
            return
        if not action.evidence_candidate_ids:
            raise ValueError("answer requires evidence_candidate_ids or insufficient_evidence=true")
        supported_ids = {
            observation.candidate_id
            for observation in state.observations
            if observation.verdict == "support"
        }
        unsupported = [candidate_id for candidate_id in action.evidence_candidate_ids if candidate_id not in supported_ids]
        if unsupported:
            raise ValueError(
                "answer evidence must have a supporting visual observation: " + ", ".join(unsupported)
            )
        observed_intervals = _observation_intervals(state, action.evidence_candidate_ids)
        for answer_start, answer_end in action.evidence_intervals:
            if not any(
                float(answer_end) >= observed_start and float(answer_start) <= observed_end
                for observed_start, observed_end in observed_intervals
            ):
                raise ValueError(
                    f"answer evidence interval [{answer_start}, {answer_end}] is not backed by a supporting observation"
                )


def compact_evidence_state(state: EvidenceState) -> Dict[str, Any]:
    candidates: List[Dict[str, Any]] = []
    for candidate in state.candidates.values():
        metadata = candidate.metadata
        hint = str(
            metadata.get("caption")
            or metadata.get("document_text")
            or metadata.get("match_text")
            or ""
        )
        candidates.append(
            {
                "candidate_id": candidate.candidate_id,
                "source": candidate.source,
                "start_sec": candidate.start_sec,
                "end_sec": candidate.end_sec,
                "retrieval_score": candidate.retrieval_score,
                "query": candidate.query,
                "hint": " ".join(hint.split())[:500],
                "parent_candidate_id": metadata.get("parent_candidate_id"),
            }
        )
    return {
        "question": state.question,
        "timeline": dict(state.timeline),
        "candidates": candidates,
        "observations": [observation.model_dump(mode="json") for observation in state.observations],
        "recent_actions": state.action_history[-10:],
        "remaining_budget": dict(state.remaining_budget),
        "source_rankings": dict(state.source_rankings),
    }


def _time_filter_values(value: Optional[TimeFilter]) -> Tuple[float, float, str]:
    if value is None:
        return 0.0, float("inf"), "auto"
    return (
        float(value.start_sec),
        float("inf") if value.end_sec is None else float(value.end_sec),
        str(value.time_mode),
    )


def _source_rank_key(source: str, query: str) -> str:
    return f"{source}:{query}"


class ReActToolExecutor:
    def __init__(self, *, store: Any, state: EvidenceState) -> None:
        self.store = store
        self.state = state
        self.inspector_timeout_s = max(1.0, float(get_settings().llm_inspector_timeout_s))

    def _save_candidates(self, candidates: List[Candidate], *, source: str, query: str) -> None:
        for candidate in candidates:
            self.state.candidates[candidate.candidate_id] = candidate
        key = _source_rank_key(source, query)
        self.state.source_rankings.setdefault(key, []).append([candidate.candidate_id for candidate in candidates])

    async def embedding_search(self, action: EmbeddingSearchAction) -> Dict[str, Any]:
        min_time, max_time, time_mode = _time_filter_values(action.time_filter)
        if action.time_filter is None:
            frames = await self.store.list_frames()
        else:
            frames = await self.store.list_frames_in_time_range(
                min_time=min_time,
                max_time=max_time,
                time_mode=time_mode,
            )
        if not frames:
            self._save_candidates([], source="frame", query=action.query)
            return {"candidates": [], "source": "frame", "query": action.query}

        query_embeddings = await self.store.embed_texts(texts=[action.query])
        query_embedding = query_embeddings[0]
        ranked = self.store.topk_by_image_text(
            frames=frames,
            query_text_emb=query_embedding,
            top_k=action.top_k,
        )
        candidates: List[Candidate] = []
        for frame, score in ranked:
            frame_id = str(frame.frame_id)
            use_absolute = time_mode == "absolute" or (
                time_mode == "auto" and frame.absolute_t is not None
            )
            candidate_time = float(frame.absolute_t) if use_absolute and frame.absolute_t is not None else float(frame.t)
            resolved_time_mode = "absolute" if use_absolute else "relative"
            candidates.append(
                Candidate(
                    candidate_id=f"frame:{frame_id}",
                    source="frame",
                    start_sec=candidate_time,
                    end_sec=candidate_time,
                    retrieval_score=float(score),
                    query=action.query,
                    metadata={
                        "frame_id": frame_id,
                        "absolute_t": frame.absolute_t,
                        "memory_tier": frame.memory_tier,
                        "event_id": frame.event_id,
                        "relative_t": float(frame.t),
                        "time_mode": resolved_time_mode,
                    },
                )
            )
        self._save_candidates(candidates, source="frame", query=action.query)
        return {
            "candidates": [candidate.model_dump(mode="json") for candidate in candidates],
            "source": "frame",
            "query": action.query,
        }

    async def memory_search(self, action: MemorySearchAction) -> Dict[str, Any]:
        min_time, max_time, time_mode = _time_filter_values(action.time_filter)
        kind = "event" if action.source == "event" else "summary"
        layer = "long" if action.source == "event" else "summary"
        hits = await self.store.search_memory_documents(
            query=action.query,
            top_k=action.top_k,
            layer=layer,
            kind=kind,
            min_time=min_time,
            max_time=max_time,
            time_mode=time_mode,
            summary_filter=action.summary_filter if action.source == "summary" else None,
        )
        candidates: List[Candidate] = []
        for index, hit in enumerate(hits):
            doc_id = str(hit.get("doc_id") or f"{action.source}-{index}")
            time_range = hit.get("time_range") if isinstance(hit.get("time_range"), dict) else {}
            absolute_start = time_range.get("absolute_start_t", hit.get("absolute_t"))
            absolute_end = time_range.get("absolute_end_t", absolute_start)
            use_absolute = time_mode == "absolute" or (time_mode == "auto" and absolute_start is not None)
            if use_absolute and absolute_start is not None:
                start_sec = float(absolute_start)
                end_sec = float(absolute_end if absolute_end is not None else absolute_start)
                resolved_time_mode = "absolute"
            else:
                start_sec = float(time_range.get("start_t", hit.get("t", 0.0)) or 0.0)
                end_sec = float(time_range.get("end_t", start_sec) or start_sec)
                resolved_time_mode = "relative"
            candidates.append(
                Candidate(
                    candidate_id=f"{action.source}:{doc_id}",
                    source=action.source,
                    start_sec=start_sec,
                    end_sec=max(start_sec, end_sec),
                    retrieval_score=float(hit["score"]) if hit.get("score") is not None else None,
                    query=action.query,
                    metadata={
                        "doc_id": doc_id,
                        "frame_id": hit.get("frame_id"),
                        "frame_ids": list(hit.get("frame_ids") or []),
                        "caption": hit.get("caption", ""),
                        "document_text": hit.get("document_text", ""),
                        "layer": hit.get("layer"),
                        "kind": hit.get("kind"),
                        "absolute_t": hit.get("absolute_t"),
                        "time_range": dict(time_range),
                        "time_mode": resolved_time_mode,
                        "metadata": dict(hit.get("metadata") or {}),
                    },
                )
            )
        self._save_candidates(candidates, source=action.source, query=action.query)
        return {
            "candidates": [candidate.model_dump(mode="json") for candidate in candidates],
            "source": action.source,
            "query": action.query,
        }

    async def _candidate_frames(self, candidate: Candidate, sampling: SamplingSpec) -> List[Any]:
        time_mode = str(candidate.metadata.get("time_mode") or "relative")
        min_time = float(candidate.start_sec) - float(sampling.before_sec)
        if time_mode != "absolute":
            min_time = max(0.0, min_time)
        max_time = float(candidate.end_sec) + float(sampling.after_sec)
        frames = await self.store.list_frames_in_time_range(
            min_time=min_time,
            max_time=max_time,
            time_mode=time_mode,
        )
        if not frames:
            frame_ids = [str(item) for item in candidate.metadata.get("frame_ids", []) if str(item)]
            frame_id = str(candidate.metadata.get("frame_id") or "")
            if frame_id:
                frame_ids.insert(0, frame_id)
            if frame_ids:
                frames = await self.store.list_frames_by_ids(list(dict.fromkeys(frame_ids)))
        if not frames:
            return []
        use_absolute = time_mode == "absolute"
        frames.sort(
            key=lambda frame: (
                float(frame.absolute_t)
                if use_absolute and frame.absolute_t is not None
                else float(frame.t)
            )
        )
        min_gap = 1.0 / float(sampling.fps)
        sampled: List[Any] = []
        last_t: Optional[float] = None
        for frame in frames:
            frame_t = (
                float(frame.absolute_t)
                if use_absolute and frame.absolute_t is not None
                else float(frame.t)
            )
            if last_t is None or frame_t - last_t >= min_gap - 1e-6:
                sampled.append(frame)
                last_t = frame_t
        if not sampled:
            sampled = [frames[len(frames) // 2]]
        if len(sampled) > sampling.max_frames:
            if sampling.max_frames == 1:
                sampled = [sampled[len(sampled) // 2]]
            else:
                last_index = len(sampled) - 1
                indices = [round(i * last_index / (sampling.max_frames - 1)) for i in range(sampling.max_frames)]
                sampled = [sampled[index] for index in dict.fromkeys(indices)]
        return sampled

    async def visual_inspect(self, action: VisualInspectAction) -> Dict[str, Any]:
        observations: List[VisualObservation] = []
        errors: List[Dict[str, Any]] = []
        for candidate_id in list(dict.fromkeys(action.candidate_ids)):
            candidate = self.state.candidates[candidate_id]
            frames = await self._candidate_frames(candidate, action.sampling)
            if not frames:
                errors.append({"candidate_id": candidate_id, "error": "no_frames"})
                continue
            try:
                result = await asyncio.wait_for(
                    self.store.inspect_frames_structured(frames, action.query),
                    timeout=self.inspector_timeout_s,
                )
            except asyncio.TimeoutError:
                errors.append({"candidate_id": candidate_id, "error": "timeout"})
                continue
            except Exception as exc:
                errors.append(
                    {
                        "candidate_id": candidate_id,
                        "error": "api_error",
                        "detail": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue
            if not isinstance(result, dict) or result.get("status") != "success":
                errors.append(
                    {
                        "candidate_id": candidate_id,
                        "error": str((result or {}).get("error") or "invalid_inspection_result"),
                        "detail": str((result or {}).get("detail") or ""),
                        "raw_model_text": str((result or {}).get("raw_model_text") or ""),
                        "response_metadata": (result or {}).get("response_metadata") or {},
                    }
                )
                continue
            use_absolute = str(candidate.metadata.get("time_mode") or "relative") == "absolute"
            frame_times = [
                float(frame.absolute_t)
                if use_absolute and frame.absolute_t is not None
                else float(frame.t)
                for frame in frames
            ]
            observation = VisualObservation(
                observation_id=f"observation:{len(self.state.observations) + len(observations) + 1}",
                candidate_id=candidate_id,
                verdict=result.get("verdict"),
                description=str(result.get("description") or ""),
                observed_intervals=[(min(frame_times), max(frame_times))],
                sampling={
                    **action.sampling.model_dump(mode="json"),
                    "frame_count": len(frames),
                    "frame_times": frame_times,
                    "model_response": result.get("response_metadata") or {},
                },
                confidence=result.get("confidence"),
                raw_model_text=str(result.get("raw_model_text") or ""),
            )
            observations.append(observation)
        self.state.observations.extend(observations)
        return {
            "observations": [observation.model_dump(mode="json") for observation in observations],
            "errors": errors,
        }

    async def expand_interval(self, action: ExpandIntervalAction) -> Dict[str, Any]:
        candidates: List[Candidate] = []
        serial = len([key for key in self.state.candidates if key.startswith("expanded:")])
        for candidate_id in list(dict.fromkeys(action.candidate_ids)):
            parent = self.state.candidates[candidate_id]
            serial += 1
            time_mode = str(parent.metadata.get("time_mode") or "relative")
            start_sec = float(parent.start_sec) - float(action.before_sec)
            if time_mode != "absolute":
                start_sec = max(0.0, start_sec)
            expanded = Candidate(
                candidate_id=f"expanded:{serial}:{candidate_id}",
                source="expanded_interval",
                start_sec=start_sec,
                end_sec=float(parent.end_sec) + float(action.after_sec),
                retrieval_score=None,
                query=parent.query,
                metadata={
                    "parent_candidate_id": candidate_id,
                    "time_mode": time_mode,
                },
            )
            candidates.append(expanded)
        self._save_candidates(candidates, source="expanded_interval", query=action.purpose)
        return {"candidates": [candidate.model_dump(mode="json") for candidate in candidates]}

    async def scan_timeline(self, action: ScanTimelineAction) -> Dict[str, Any]:
        stride = float(action.stride_sec or action.window_sec)
        candidates: List[Candidate] = []
        cursor = float(action.start_sec)
        index = 0
        while cursor < float(action.end_sec) and index < int(action.max_windows):
            end_sec = min(float(action.end_sec), cursor + float(action.window_sec))
            candidate = Candidate(
                candidate_id=f"scan:{cursor:.3f}:{end_sec:.3f}",
                source="timeline_scan",
                start_sec=cursor,
                end_sec=end_sec,
                retrieval_score=None,
                query=action.query,
                metadata={"time_mode": action.time_mode, "scan_index": index},
            )
            candidates.append(candidate)
            cursor += stride
            index += 1
        self._save_candidates(candidates, source="timeline_scan", query=action.query)
        return {"candidates": [candidate.model_dump(mode="json") for candidate in candidates]}

    async def compare_candidates(self, action: CompareCandidatesAction) -> Dict[str, Any]:
        frames: List[Any] = []
        frame_labels: List[Dict[str, Any]] = []
        for candidate_id in list(dict.fromkeys(action.candidate_ids)):
            candidate = self.state.candidates[candidate_id]
            selected = await self._candidate_frames(candidate, action.sampling)
            frame_labels.append(
                {
                    "candidate_id": candidate_id,
                    "frame_count": len(selected),
                    "interval": [candidate.start_sec, candidate.end_sec],
                }
            )
            frames.extend(selected)
        if not frames:
            return {"comparison": None, "errors": [{"error": "no_frames"}], "candidate_frames": frame_labels}
        prompt = (
            f"{action.query}\nCompare the listed candidates in order and state which candidate is best supported. "
            f"Candidate layout: {json.dumps(frame_labels, ensure_ascii=False)}"
        )
        try:
            result = await asyncio.wait_for(
                self.store.inspect_frames_structured(frames, prompt),
                timeout=self.inspector_timeout_s,
            )
        except asyncio.TimeoutError:
            return {"comparison": None, "errors": [{"error": "timeout"}], "candidate_frames": frame_labels}
        except Exception as exc:
            return {
                "comparison": None,
                "errors": [{"error": "api_error", "detail": f"{type(exc).__name__}: {exc}"}],
                "candidate_frames": frame_labels,
            }
        if not isinstance(result, dict) or result.get("status") != "success":
            return {"comparison": None, "errors": [result], "candidate_frames": frame_labels}
        return {"comparison": result, "candidate_frames": frame_labels, "errors": []}

    async def execute(self, action: PlannerAction) -> Dict[str, Any]:
        if isinstance(action, EmbeddingSearchAction):
            return await self.embedding_search(action)
        if isinstance(action, VisualInspectAction):
            return await self.visual_inspect(action)
        if isinstance(action, MemorySearchAction):
            return await self.memory_search(action)
        if isinstance(action, ExpandIntervalAction):
            return await self.expand_interval(action)
        if isinstance(action, ScanTimelineAction):
            return await self.scan_timeline(action)
        if isinstance(action, CompareCandidatesAction):
            return await self.compare_candidates(action)
        raise ValueError(f"action is not executable as a tool: {action.name}")


def _tool_result_summary(result: Dict[str, Any]) -> Dict[str, Any]:
    candidates = result.get("candidates") if isinstance(result.get("candidates"), list) else []
    observations = result.get("observations") if isinstance(result.get("observations"), list) else []
    errors = result.get("errors") if isinstance(result.get("errors"), list) else []
    summary: Dict[str, Any] = {
        "candidate_ids": [item.get("candidate_id") for item in candidates if isinstance(item, dict)],
        "observations": observations,
        "errors": errors,
    }
    if result.get("comparison") is not None:
        summary["comparison"] = result.get("comparison")
    return summary


def _observation_intervals(state: EvidenceState, candidate_ids: List[str]) -> List[Tuple[float, float]]:
    intervals: List[Tuple[float, float]] = []
    for observation in state.observations:
        if observation.candidate_id not in candidate_ids or observation.verdict != "support":
            continue
        for interval in observation.observed_intervals:
            normalized = (float(interval[0]), float(interval[1]))
            if normalized not in intervals:
                intervals.append(normalized)
    return intervals


def _final_result(
    *,
    state: EvidenceState,
    action: Optional[AnswerAction],
    started_at: float,
    termination_reason: str,
) -> Dict[str, Any]:
    if action is None:
        answer_text = "Insufficient evidence to answer the question from the inspected video intervals."
        evidence_ids: List[str] = []
        evidence_intervals: List[Tuple[float, float]] = []
        reason = termination_reason
        insufficient = True
    else:
        answer_text = action.answer
        evidence_ids = list(dict.fromkeys(action.evidence_candidate_ids))
        evidence_intervals = list(action.evidence_intervals) or _observation_intervals(state, evidence_ids)
        reason = action.reason
        insufficient = bool(action.insufficient_evidence)

    best: Dict[str, Any] = {"caption": answer_text, "t": 0.0}
    if evidence_ids:
        candidate = state.candidates[evidence_ids[0]]
        observation = next(
            (
                item
                for item in reversed(state.observations)
                if item.candidate_id == candidate.candidate_id and item.verdict == "support"
            ),
            None,
        )
        best = {
            "candidate_id": candidate.candidate_id,
            "caption": observation.description if observation is not None else answer_text,
            "t": candidate.start_sec,
            "time_range": {"start_t": candidate.start_sec, "end_t": candidate.end_sec},
        }
    return {
        "question": state.question,
        "answer": answer_text,
        "found": bool(not insufficient and evidence_ids),
        "insufficient_evidence": insufficient,
        "evidence_candidate_ids": evidence_ids,
        "evidence_intervals": [list(interval) for interval in evidence_intervals],
        "reason": reason,
        "candidates": [candidate.model_dump(mode="json") for candidate in state.candidates.values()],
        "observations": [observation.model_dump(mode="json") for observation in state.observations],
        "action_history": list(state.action_history),
        "turns": list(state.action_history),
        "source_rankings": dict(state.source_rankings),
        "remaining_budget": dict(state.remaining_budget),
        "termination_reason": termination_reason,
        "best": best,
        "duration_s": time.time() - started_at,
    }


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


async def search_generator(
    semantic: str,
    store_instance: Optional[Any] = None,
    chat_history: Optional[List[Dict[str, Any]]] = None,
    *,
    planner_instance: Optional[Planner] = None,
    max_turns: Optional[int] = None,
    action_budgets: Optional[Dict[str, int]] = None,
) -> AsyncGenerator[Dict[str, Any], None]:
    """Run a structured ReAct loop while preserving the legacy streaming surface."""
    if store_instance is None:
        from vam.retrieval.frame_store import resolve_memory_store

        store_instance = resolve_memory_store()
    planner = planner_instance or LLMReActPlanner()
    if max_turns is None:
        try:
            max_turns = max(1, int(os.getenv("VAM_AGENT_MAX_TURNS", "12")))
        except Exception:
            max_turns = 12
    budgets = dict(DEFAULT_ACTION_BUDGETS)
    if action_budgets:
        for name, amount in action_budgets.items():
            if name in budgets:
                budgets[name] = max(0, int(amount))

    question = " ".join(str(semantic or "").split()).strip()
    if not question:
        yield {"type": "error", "message": "question must not be empty"}
        return
    frames = await store_instance.list_frames()
    relative_times = [float(frame.t) for frame in frames]
    absolute_times = [float(frame.absolute_t) for frame in frames if frame.absolute_t is not None]
    timeline = {
        "frame_count": len(frames),
        "relative_start_sec": min(relative_times) if relative_times else None,
        "relative_end_sec": max(relative_times) if relative_times else None,
        "absolute_start_sec": min(absolute_times) if absolute_times else None,
        "absolute_end_sec": max(absolute_times) if absolute_times else None,
        "chat_history": list(chat_history or [])[-6:],
    }
    state = EvidenceState(
        question=question,
        remaining_budget=budgets,
        timeline=timeline,
    )
    executor = ReActToolExecutor(store=store_instance, state=state)
    fingerprints: set[str] = set()
    started_at = time.time()

    for turn in range(1, int(max_turns) + 1):
        compact_state = compact_evidence_state(state)
        yield {"type": "plan", "turn": turn, "content": "Thinking...", "state": compact_state}
        plan_started = time.time()
        planner_response_metadata: Dict[str, Any] = {}
        try:
            raw_action = await _maybe_await(planner.next_action(compact_state))
            action = parse_planner_action(raw_action)
            planner_response_metadata = dict(getattr(planner, "last_response_metadata", {}) or {})
        except PlannerRequestError as exc:
            planner_response_metadata = dict(getattr(planner, "last_response_metadata", {}) or {})
            latency_ms = int((time.time() - plan_started) * 1000)
            entry = {
                "turn": turn,
                "action": "planner_request_error",
                "arguments": {},
                "result_summary": {},
                "candidate_ids": [],
                "remaining_budget": dict(state.remaining_budget),
                "latency_ms": latency_ms,
                "planner_response": planner_response_metadata,
                "error": str(exc),
            }
            state.action_history.append(entry)
            yield {
                "type": "plan_done",
                "duration": latency_ms / 1000.0,
                "response_metadata": planner_response_metadata,
            }
            yield {"type": "error", "message": "planner_request_failed", "detail": str(exc)}
            result = _final_result(
                state=state,
                action=None,
                started_at=started_at,
                termination_reason="planner_unavailable",
            )
            result["reason"] = str(exc)
            yield {"type": "answer", "content": result["answer"]}
            yield {"type": "final", "result": result}
            return
        except PlannerOutputError as exc:
            planner_response_metadata = dict(getattr(planner, "last_response_metadata", {}) or {})
            latency_ms = int((time.time() - plan_started) * 1000)
            entry = {
                "turn": turn,
                "action": "planner_output_error",
                "arguments": {},
                "result_summary": {},
                "candidate_ids": [],
                "remaining_budget": dict(state.remaining_budget),
                "latency_ms": latency_ms,
                "planner_response": planner_response_metadata,
                "error": str(exc),
            }
            state.action_history.append(entry)
            yield {
                "type": "plan_done",
                "duration": latency_ms / 1000.0,
                "response_metadata": planner_response_metadata,
            }
            yield {"type": "error", "message": "planner_action_invalid", "detail": str(exc)}
            result = _final_result(
                state=state,
                action=None,
                started_at=started_at,
                termination_reason="planner_output_invalid",
            )
            result["reason"] = str(exc)
            yield {"type": "answer", "content": result["answer"]}
            yield {"type": "final", "result": result}
            return
        except Exception as exc:
            planner_response_metadata = dict(getattr(planner, "last_response_metadata", {}) or {})
            latency_ms = int((time.time() - plan_started) * 1000)
            entry = {
                "turn": turn,
                "action": "planner_error",
                "arguments": {},
                "result_summary": {},
                "candidate_ids": [],
                "remaining_budget": dict(state.remaining_budget),
                "latency_ms": latency_ms,
                "planner_response": planner_response_metadata,
                "error": f"{type(exc).__name__}: {exc}",
            }
            state.action_history.append(entry)
            yield {
                "type": "plan_done",
                "duration": latency_ms / 1000.0,
                "response_metadata": planner_response_metadata,
            }
            yield {"type": "error", "message": "planner_action_invalid", "detail": entry["error"]}
            continue

        plan_latency_ms = int((time.time() - plan_started) * 1000)
        yield {
            "type": "plan_done",
            "duration": plan_latency_ms / 1000.0,
            "response_metadata": planner_response_metadata,
        }
        yield {"type": "thought", "content": str(getattr(action, "purpose", getattr(action, "reason", "")))}

        try:
            validate_action(action, state, fingerprints=fingerprints)
        except Exception as exc:
            entry = {
                "turn": turn,
                "action": action.name,
                "arguments": action.model_dump(mode="json", exclude_none=True),
                "result_summary": {},
                "candidate_ids": _candidate_refs(action),
                "remaining_budget": dict(state.remaining_budget),
                "latency_ms": plan_latency_ms,
                "planner_response": planner_response_metadata,
                "error": str(exc),
            }
            state.action_history.append(entry)
            yield {"type": "error", "message": "planner_action_rejected", "detail": str(exc)}
            continue

        fingerprints.add(_action_fingerprint(action))
        state.remaining_budget[action.name] = max(0, int(state.remaining_budget[action.name]) - 1)

        if isinstance(action, AnswerAction):
            entry = {
                "turn": turn,
                "action": "answer",
                "arguments": action.model_dump(mode="json", exclude_none=True),
                "result_summary": {
                    "answer": action.answer,
                    "evidence_candidate_ids": list(action.evidence_candidate_ids),
                    "evidence_intervals": [list(interval) for interval in action.evidence_intervals],
                    "insufficient_evidence": action.insufficient_evidence,
                },
                "candidate_ids": list(action.evidence_candidate_ids),
                "remaining_budget": dict(state.remaining_budget),
                "latency_ms": plan_latency_ms,
                "planner_response": planner_response_metadata,
                "error": None,
            }
            state.action_history.append(entry)
            result = _final_result(
                state=state,
                action=action,
                started_at=started_at,
                termination_reason="planner_answer",
            )
            yield {"type": "answer", "content": result["answer"]}
            yield {"type": "final", "result": result}
            return

        arguments = action.model_dump(mode="json", exclude_none=True)
        yield {"type": "tool_use", "tool": action.name, "input": arguments}
        if isinstance(action, VisualInspectAction):
            yield {
                "type": "inspection_start",
                "count": len(action.candidate_ids),
                "query": action.query,
                "sampling": action.sampling.model_dump(mode="json"),
            }
        elif isinstance(action, (EmbeddingSearchAction, MemorySearchAction, ScanTimelineAction)):
            yield {"type": "search_start", "action": action.name, "query": getattr(action, "query", "")}

        tool_started = time.time()
        error: Optional[str] = None
        try:
            tool_result = await executor.execute(action)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            tool_result = {"candidates": [], "observations": [], "errors": [{"error": "tool_error", "detail": error}]}
        latency_ms = int((time.time() - tool_started) * 1000)
        summary = _tool_result_summary(tool_result)
        if error is None and summary.get("errors"):
            error = "tool_reported_errors: " + json.dumps(summary["errors"], ensure_ascii=False)[:1000]
        candidate_ids = list(summary.get("candidate_ids") or _candidate_refs(action))
        entry = {
            "turn": turn,
            "action": action.name,
            "arguments": arguments,
            "result_summary": summary,
            "candidate_ids": candidate_ids,
            "remaining_budget": dict(state.remaining_budget),
            "latency_ms": latency_ms,
            "planner_response": planner_response_metadata,
            "error": error,
        }
        state.action_history.append(entry)
        yield {"type": "tool_result", "tool": action.name, "result": tool_result}
        if isinstance(action, VisualInspectAction):
            yield {"type": "inspection_done", "duration": latency_ms / 1000.0, "result": summary}
        elif isinstance(action, (EmbeddingSearchAction, MemorySearchAction, ScanTimelineAction)):
            yield {
                "type": "search_done",
                "query": getattr(action, "query", ""),
                "hits": len(tool_result.get("candidates") or []),
                "results": tool_result.get("candidates") or [],
                "source": getattr(action, "source", action.name),
            }

    result = _final_result(
        state=state,
        action=None,
        started_at=started_at,
        termination_reason="max_turns",
    )
    yield {"type": "answer", "content": result["answer"]}
    yield {"type": "final", "result": result}


async def search(
    semantic: str,
    store_instance: Optional[Any] = None,
    chat_history: Optional[List[Dict[str, Any]]] = None,
    *,
    planner_instance: Optional[Planner] = None,
    max_turns: Optional[int] = None,
    action_budgets: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    async for event in search_generator(
        semantic,
        store_instance,
        chat_history,
        planner_instance=planner_instance,
        max_turns=max_turns,
        action_budgets=action_budgets,
    ):
        if event.get("type") == "final" and isinstance(event.get("result"), dict):
            result = event["result"]
    return result
