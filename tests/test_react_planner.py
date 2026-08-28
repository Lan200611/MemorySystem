from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from vam.retrieval.agent_search import search_generator
from vam.config import get_settings
from vam.retrieval.frame_store import FrameStore, parse_visual_inspection_response
from vam.retrieval.react_planner import (
    AnswerAction,
    Candidate,
    EmbeddingSearchAction,
    EvidenceState,
    ExpandIntervalAction,
    LLMReActPlanner,
    MemorySearchAction,
    PlannerOutputError,
    PlannerRequestError,
    ReActToolExecutor,
    ScanTimelineAction,
    VisualObservation,
    VisualInspectAction,
    _action_fingerprint,
    parse_planner_action,
    parse_planner_text,
    validate_action,
)


@dataclass
class FakeFrame:
    frame_id: str
    t: float
    image_data_uri: str = "data:image/jpeg;base64,AA=="
    img_emb: Any = None
    absolute_t: Optional[float] = None
    memory_tier: Optional[str] = "recent"
    event_id: Optional[str] = None


class FakeStore:
    def __init__(self, inspection_results: Optional[List[Dict[str, Any]]] = None) -> None:
        self.frames = [FakeFrame("bear", 10.0), FakeFrame("fox", 20.0)]
        self.inspection_results = list(inspection_results or [])

    async def list_frames(self) -> List[FakeFrame]:
        return list(self.frames)

    async def list_frames_in_time_range(
        self,
        *,
        min_time: float,
        max_time: float,
        time_mode: str,
    ) -> List[FakeFrame]:
        del time_mode
        return [frame for frame in self.frames if min_time <= frame.t <= max_time]

    async def list_frames_by_ids(self, frame_ids: List[str]) -> List[FakeFrame]:
        wanted = set(frame_ids)
        return [frame for frame in self.frames if frame.frame_id in wanted]

    async def embed_texts(self, *, texts: List[str]) -> List[List[float]]:
        self.last_embedding_queries = list(texts)
        return [[1.0, 0.0]]

    def topk_by_image_text(
        self,
        *,
        frames: List[FakeFrame],
        query_text_emb: Any,
        top_k: int,
    ) -> List[Any]:
        del query_text_emb
        scores = {"bear": 0.91, "fox": 0.30}
        return [(frame, scores[frame.frame_id]) for frame in frames[:top_k]]

    async def inspect_frames_structured(self, frames: List[FakeFrame], query: str) -> Dict[str, Any]:
        self.last_inspection = {"frame_ids": [frame.frame_id for frame in frames], "query": query}
        if not self.inspection_results:
            return {
                "status": "error",
                "error": "empty_response",
                "detail": "no queued response",
                "raw_model_text": "",
            }
        return self.inspection_results.pop(0)

    async def search_memory_documents(self, **kwargs: Any) -> List[Dict[str, Any]]:
        source = kwargs["kind"]
        return [
            {
                "doc_id": f"{source}-1",
                "frame_id": "fox",
                "frame_ids": ["fox"],
                "t": 18.0,
                "score": 0.77,
                "caption": f"{source} clue",
                "document_text": f"{source} document",
                "time_range": {"start_t": 18.0, "end_t": 22.0},
                "layer": "summary" if source == "summary" else "long",
                "kind": source,
            }
        ]


class ScriptedPlanner:
    def __init__(self, actions: List[Dict[str, Any]]) -> None:
        self.actions = list(actions)
        self.states: List[Dict[str, Any]] = []

    async def next_action(self, compact_state: Dict[str, Any]) -> Dict[str, Any]:
        self.states.append(compact_state)
        return self.actions.pop(0)


class UnavailablePlanner:
    def __init__(self) -> None:
        self.calls = 0

    async def next_action(self, compact_state: Dict[str, Any]) -> Dict[str, Any]:
        del compact_state
        self.calls += 1
        raise PlannerRequestError("ConnectError: local LLM proxy is unavailable")


class InvalidOutputPlanner:
    def __init__(self) -> None:
        self.calls = 0

    async def next_action(self, compact_state: Dict[str, Any]) -> Dict[str, Any]:
        del compact_state
        self.calls += 1
        raise PlannerOutputError("invalid output after retry; raw='not json'")


class FailingPlannerClient:
    async def chat(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise ConnectionError("proxy refused the connection")


class SequenceChatClient:
    def __init__(self, responses: List[Any]) -> None:
        self.responses = list(responses)
        self.calls: List[Dict[str, Any]] = []

    async def chat(self, messages: List[Dict[str, Any]], **kwargs: Any) -> Any:
        self.calls.append({"messages": messages, **kwargs})
        return self.responses.pop(0)


class VisualInspectionParsingTests(unittest.TestCase):
    def test_parses_all_three_verdicts(self) -> None:
        for verdict in ("support", "contradict", "uncertain"):
            result = parse_visual_inspection_response(
                f'{{"verdict":"{verdict}","description":"visible details","confidence":0.5}}'
            )
            self.assertEqual(result["status"], "success")
            self.assertEqual(result["verdict"], verdict)

    def test_malformed_empty_and_invalid_responses_are_errors(self) -> None:
        self.assertEqual(parse_visual_inspection_response("")["error"], "empty_response")
        self.assertEqual(parse_visual_inspection_response("not json")["error"], "malformed_json")
        invalid = parse_visual_inspection_response(
            '{"verdict":"yes","description":"looks relevant","confidence":0.8}'
        )
        self.assertEqual(invalid["error"], "invalid_verdict")


class VisualInspectionRetryTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _store_with_client(client: SequenceChatClient) -> FrameStore:
        store = object.__new__(FrameStore)
        store._vlm_client = client
        return store

    async def test_truncated_json_retries_once_with_larger_budget(self) -> None:
        first_text = '{"verdict":"support","description":"A fox is visi'
        second_text = (
            '{"verdict":"support","description":"A fox is visible.","confidence":0.91}'
        )
        client = SequenceChatClient(
            [
                (
                    first_text,
                    {
                        "model": "test-inspector",
                        "choices": [{"finish_reason": "length"}],
                        "usage": {
                            "completion_tokens": 768,
                            "completion_tokens_details": {"reasoning_tokens": 700},
                        },
                    },
                ),
                (
                    second_text,
                    {
                        "model": "test-inspector",
                        "choices": [{"finish_reason": "stop"}],
                        "usage": {"completion_tokens": 40},
                    },
                ),
            ]
        )
        result = await self._store_with_client(client).inspect_frames_structured(
            [FakeFrame("fox", 20.0)],
            "Is a fox visible?",
        )

        cfg = get_settings()
        self.assertEqual(result["status"], "success")
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(client.calls[0]["max_tokens"], max(64, int(cfg.llm_inspector_max_tokens)))
        self.assertEqual(
            client.calls[1]["max_tokens"],
            max(int(cfg.llm_inspector_max_tokens), int(cfg.llm_inspector_retry_max_tokens)),
        )
        metadata = result["response_metadata"]
        self.assertEqual(metadata["selected_attempt"], 2)
        self.assertEqual(metadata["attempts"][0]["finish_reason"], "length")
        self.assertEqual(metadata["attempts"][0]["reasoning_tokens"], 700)

    async def test_non_truncated_malformed_output_is_not_retried(self) -> None:
        client = SequenceChatClient(
            [
                (
                    "not json",
                    {
                        "model": "test-inspector",
                        "choices": [{"finish_reason": "stop"}],
                        "usage": {"completion_tokens": 3},
                    },
                )
            ]
        )
        result = await self._store_with_client(client).inspect_frames_structured(
            [FakeFrame("fox", 20.0)],
            "Is a fox visible?",
        )

        self.assertEqual(result["error"], "malformed_json")
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(result["response_metadata"]["selected_attempt"], 1)


class ReActModelTests(unittest.TestCase):
    def test_planner_text_accepts_prose_action_alias_and_thought(self) -> None:
        action = parse_planner_text(
            'I will retrieve candidates.\n```json\n'
            '{"action":"embedding_search","query":"fox","source":"frame","top_k":3,'
            '"thought":"recall possible fox frames"}\n```'
        )
        self.assertEqual(action.name, "embedding_search")
        self.assertEqual(action.purpose, "recall possible fox frames")

    def test_invalid_planner_text_preserves_output_error_type(self) -> None:
        with self.assertRaises(PlannerOutputError):
            parse_planner_text("I have no JSON action to return")

    def test_candidate_serialization_keeps_score_semantics(self) -> None:
        candidate = Candidate(
            candidate_id="frame:fox",
            source="frame",
            start_sec=20.0,
            end_sec=20.0,
            retrieval_score=0.3,
            query="fox",
        )
        payload = candidate.model_dump()
        self.assertEqual(payload["retrieval_score"], 0.3)
        self.assertNotIn("found", payload)
        self.assertNotIn("score", payload)

    def test_unknown_candidate_reference_is_rejected(self) -> None:
        state = EvidenceState(
            question="fox?",
            remaining_budget={"visual_inspect": 1},
        )
        action = parse_planner_action(
            {
                "name": "visual_inspect",
                "candidate_ids": ["frame:missing"],
                "query": "Is a fox visible?",
                "purpose": "verify candidate",
            }
        )
        with self.assertRaisesRegex(ValueError, "unknown candidate_id"):
            validate_action(action, state)

    def test_exhausted_action_budget_is_rejected(self) -> None:
        state = EvidenceState(
            question="fox?",
            remaining_budget={"embedding_search": 0},
        )
        action = EmbeddingSearchAction(
            name="embedding_search",
            query="fox",
            source="frame",
            top_k=2,
            purpose="recall candidates",
        )
        with self.assertRaisesRegex(ValueError, "budget exhausted"):
            validate_action(action, state)

    def test_answer_interval_must_trace_to_supporting_observation(self) -> None:
        candidate = Candidate(
            candidate_id="frame:fox",
            source="frame",
            start_sec=20.0,
            end_sec=20.0,
            retrieval_score=0.3,
            query="fox",
        )
        state = EvidenceState(
            question="fox?",
            candidates={candidate.candidate_id: candidate},
            observations=[
                VisualObservation(
                    observation_id="observation:1",
                    candidate_id=candidate.candidate_id,
                    verdict="support",
                    description="A fox is visible.",
                    observed_intervals=[(19.0, 21.0)],
                )
            ],
            remaining_budget={"answer": 1},
        )
        action = AnswerAction(
            name="answer",
            answer="A fox appears.",
            evidence_candidate_ids=[candidate.candidate_id],
            evidence_intervals=[(100.0, 101.0)],
            reason="visual support",
        )
        with self.assertRaisesRegex(ValueError, "not backed"):
            validate_action(action, state)

    def test_repeat_detection_ignores_reworded_purpose(self) -> None:
        state = EvidenceState(question="fox?", remaining_budget={"embedding_search": 2})
        first = EmbeddingSearchAction(
            name="embedding_search",
            query="fox",
            source="frame",
            top_k=2,
            purpose="recall candidates",
        )
        repeated = first.model_copy(update={"purpose": "try the same retrieval again"})
        with self.assertRaisesRegex(ValueError, "repeated action"):
            validate_action(repeated, state, fingerprints={_action_fingerprint(first)})


class ReActToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_embedding_search_only_returns_candidates(self) -> None:
        state = EvidenceState(question="fox?")
        executor = ReActToolExecutor(store=FakeStore(), state=state)
        result = await executor.embedding_search(
            EmbeddingSearchAction(
                name="embedding_search",
                query="small orange fox",
                source="frame",
                top_k=2,
                purpose="recall candidates",
            )
        )
        self.assertEqual([item["candidate_id"] for item in result["candidates"]], ["frame:bear", "frame:fox"])
        self.assertNotIn("found", result)
        self.assertNotIn("answer", result)

    async def test_invalid_inspection_result_is_not_recorded_as_observation(self) -> None:
        state = EvidenceState(
            question="fox?",
            candidates={
                "frame:fox": Candidate(
                    candidate_id="frame:fox",
                    source="frame",
                    start_sec=20.0,
                    end_sec=20.0,
                    retrieval_score=0.3,
                    query="fox",
                    metadata={"frame_id": "fox", "time_mode": "relative"},
                )
            },
        )
        executor = ReActToolExecutor(
            store=FakeStore(
                [{"status": "error", "error": "malformed_json", "raw_model_text": "nope"}]
            ),
            state=state,
        )
        result = await executor.visual_inspect(
            VisualInspectAction(
                name="visual_inspect",
                candidate_ids=["frame:fox"],
                query="Is a fox visible?",
                purpose="verify the fox",
            )
        )
        self.assertEqual(result["observations"], [])
        self.assertEqual(result["errors"][0]["error"], "malformed_json")
        self.assertEqual(state.observations, [])

    async def test_memory_sources_keep_independent_rankings(self) -> None:
        state = EvidenceState(question="what happened?")
        executor = ReActToolExecutor(store=FakeStore(), state=state)
        event_result = await executor.memory_search(
            MemorySearchAction(
                name="memory_search",
                query="animal entered",
                source="event",
                top_k=3,
                purpose="find event clues",
            )
        )
        summary_result = await executor.memory_search(
            MemorySearchAction(
                name="memory_search",
                query="animal entered",
                source="summary",
                top_k=3,
                purpose="find summary clues",
            )
        )
        self.assertEqual(event_result["candidates"][0]["source"], "event")
        self.assertEqual(summary_result["candidates"][0]["source"], "summary")
        self.assertEqual(
            set(state.source_rankings),
            {"event:animal entered", "summary:animal entered"},
        )

    async def test_expand_and_scan_create_unscored_fallback_candidates(self) -> None:
        parent = Candidate(
            candidate_id="frame:fox",
            source="frame",
            start_sec=20.0,
            end_sec=20.0,
            retrieval_score=0.3,
            query="fox",
            metadata={"time_mode": "relative"},
        )
        state = EvidenceState(question="fox?", candidates={parent.candidate_id: parent})
        executor = ReActToolExecutor(store=FakeStore(), state=state)
        expanded = await executor.expand_interval(
            ExpandIntervalAction(
                name="expand_interval",
                candidate_ids=[parent.candidate_id],
                before_sec=3.0,
                after_sec=4.0,
                purpose="look around the candidate",
            )
        )
        scanned = await executor.scan_timeline(
            ScanTimelineAction(
                name="scan_timeline",
                query="fox",
                start_sec=0.0,
                end_sec=30.0,
                window_sec=10.0,
                max_windows=3,
                purpose="fallback scan",
            )
        )
        self.assertEqual(expanded["candidates"][0]["start_sec"], 17.0)
        self.assertEqual(expanded["candidates"][0]["end_sec"], 24.0)
        self.assertIsNone(expanded["candidates"][0]["retrieval_score"])
        self.assertEqual(len(scanned["candidates"]), 3)
        self.assertTrue(all(item["retrieval_score"] is None for item in scanned["candidates"]))


class ReActIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def _run(self, planner: ScriptedPlanner, store: FakeStore, *, max_turns: int) -> Dict[str, Any]:
        events: List[Dict[str, Any]] = []
        async for event in search_generator(
            "视频里出现狐狸了吗？",
            store,
            planner_instance=planner,
            max_turns=max_turns,
        ):
            events.append(event)
        final = next(event for event in reversed(events) if event["type"] == "final")
        return {"events": events, "result": final["result"]}

    async def test_planner_checks_lower_ranked_candidate_after_conflict(self) -> None:
        planner = ScriptedPlanner(
            [
                {
                    "name": "embedding_search",
                    "query": "small orange fox",
                    "source": "frame",
                    "top_k": 2,
                    "purpose": "recall possible animals",
                },
                {
                    "name": "visual_inspect",
                    "candidate_ids": ["frame:bear"],
                    "query": "Is a small orange fox visible?",
                    "sampling": {"before_sec": 0, "after_sec": 0, "fps": 1, "max_frames": 4},
                    "purpose": "check the highest-ranked candidate",
                },
                {
                    "name": "visual_inspect",
                    "candidate_ids": ["frame:fox"],
                    "query": "Is a small orange fox visible?",
                    "sampling": {"before_sec": 0, "after_sec": 0, "fps": 1, "max_frames": 4},
                    "purpose": "check another candidate after contradiction",
                },
                {
                    "name": "answer",
                    "answer": "狐狸在约 20 秒处出现。",
                    "evidence_candidate_ids": ["frame:fox"],
                    "evidence_intervals": [],
                    "reason": "The second candidate has a supporting visual observation.",
                    "insufficient_evidence": False,
                },
            ]
        )
        store = FakeStore(
            [
                {
                    "status": "success",
                    "verdict": "contradict",
                    "description": "A brown bear is visible; no fox is visible in this sample.",
                    "confidence": 0.94,
                    "raw_model_text": "bear",
                },
                {
                    "status": "success",
                    "verdict": "support",
                    "description": "A small orange fox is clearly visible.",
                    "confidence": 0.91,
                    "raw_model_text": "fox",
                },
            ]
        )
        output = await self._run(planner, store, max_turns=4)
        result = output["result"]
        self.assertTrue(result["found"])
        self.assertFalse(result["insufficient_evidence"])
        self.assertEqual(result["evidence_candidate_ids"], ["frame:fox"])
        self.assertEqual(result["evidence_intervals"], [[20.0, 20.0]])
        self.assertEqual(
            [item["action"] for item in result["action_history"]],
            ["embedding_search", "visual_inspect", "visual_inspect", "answer"],
        )
        self.assertEqual([item["verdict"] for item in result["observations"]], ["contradict", "support"])

    async def test_max_turns_returns_explicit_insufficient_evidence(self) -> None:
        planner = ScriptedPlanner(
            [
                {
                    "name": "embedding_search",
                    "query": "small orange fox",
                    "source": "frame",
                    "top_k": 2,
                    "purpose": "recall candidates",
                }
            ]
        )
        output = await self._run(planner, FakeStore(), max_turns=1)
        result = output["result"]
        self.assertFalse(result["found"])
        self.assertTrue(result["insufficient_evidence"])
        self.assertEqual(result["termination_reason"], "max_turns")
        self.assertEqual(result["evidence_candidate_ids"], [])

    async def test_invalid_candidate_action_is_logged_then_planner_can_stop(self) -> None:
        planner = ScriptedPlanner(
            [
                {
                    "name": "visual_inspect",
                    "candidate_ids": ["frame:missing"],
                    "query": "Is a fox visible?",
                    "purpose": "inspect an invalid reference",
                },
                {
                    "name": "answer",
                    "answer": "现有证据不足，无法确认狐狸出现。",
                    "evidence_candidate_ids": [],
                    "evidence_intervals": [],
                    "reason": "No valid candidate has been observed.",
                    "insufficient_evidence": True,
                },
            ]
        )
        output = await self._run(planner, FakeStore(), max_turns=2)
        result = output["result"]
        self.assertTrue(result["insufficient_evidence"])
        self.assertIn("unknown candidate_id", result["action_history"][0]["error"])
        self.assertEqual(result["action_history"][1]["action"], "answer")

    async def test_planner_transport_failure_stops_without_invalid_action_loop(self) -> None:
        planner = UnavailablePlanner()
        events: List[Dict[str, Any]] = []
        async for event in search_generator(
            "视频里出现狐狸了吗？",
            FakeStore(),
            planner_instance=planner,
            max_turns=8,
        ):
            events.append(event)
        final = next(event["result"] for event in events if event["type"] == "final")
        errors = [event for event in events if event["type"] == "error"]
        self.assertEqual(planner.calls, 1)
        self.assertEqual(errors[0]["message"], "planner_request_failed")
        self.assertEqual(final["termination_reason"], "planner_unavailable")
        self.assertEqual(final["action_history"][0]["action"], "planner_request_error")

    async def test_llm_planner_classifies_client_failure_as_request_error(self) -> None:
        planner = LLMReActPlanner(client=FailingPlannerClient())
        with self.assertRaisesRegex(PlannerRequestError, "proxy refused"):
            await planner.next_action({"question": "fox?"})

    async def test_llm_planner_retries_invalid_output_with_larger_budget(self) -> None:
        client = SequenceChatClient(
            [
                (
                    '{"name":"embedding_search","query":"fox',
                    {
                        "model": "test-planner",
                        "choices": [{"finish_reason": "length"}],
                        "usage": {
                            "completion_tokens": 111,
                            "completion_tokens_details": {"reasoning_tokens": 90},
                        },
                    },
                ),
                (
                    '{"name":"embedding_search","query":"fox","source":"frame",'
                    '"top_k":2,"purpose":"recall candidates"}',
                    {
                        "model": "test-planner",
                        "choices": [{"finish_reason": "stop"}],
                        "usage": {"completion_tokens": 50},
                    },
                ),
            ]
        )
        planner = LLMReActPlanner(client=client)
        planner.initial_max_tokens = 111
        planner.retry_max_tokens = 222

        action = await planner.next_action({"question": "fox?"})

        self.assertEqual(action.name, "embedding_search")
        self.assertEqual([call["max_tokens"] for call in client.calls], [111, 222])
        metadata = planner.last_response_metadata
        self.assertEqual(metadata["selected_attempt"], 2)
        self.assertEqual(metadata["attempts"][0]["finish_reason"], "length")
        self.assertEqual(metadata["attempts"][0]["reasoning_tokens"], 90)
        self.assertGreater(metadata["attempts"][0]["returned_text_chars"], 0)

    async def test_invalid_output_after_retry_stops_the_outer_loop(self) -> None:
        planner = InvalidOutputPlanner()
        events: List[Dict[str, Any]] = []
        async for event in search_generator(
            "视频里出现狐狸了吗？",
            FakeStore(),
            planner_instance=planner,
            max_turns=8,
        ):
            events.append(event)
        final = next(event["result"] for event in events if event["type"] == "final")
        self.assertEqual(planner.calls, 1)
        self.assertEqual(final["termination_reason"], "planner_output_invalid")
        self.assertEqual(final["action_history"][0]["action"], "planner_output_error")


if __name__ == "__main__":
    unittest.main()
