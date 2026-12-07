from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import run_ovobench_vam as runner


class TestOVOBenchFailFast(unittest.TestCase):
    def test_is_fatal_billing_error_detects_402_markers(self) -> None:
        self.assertTrue(
            runner.is_fatal_billing_error(
                "Client error '402 Payment Required' for url 'https://openrouter.ai/api/v1/embeddings'"
            )
        )
        self.assertTrue(
            runner.is_fatal_billing_error(
                '{"error":{"message":"Insufficient credits","code":402}}'
            )
        )
        self.assertTrue(runner.is_fatal_billing_error("openrouter_credits exhausted"))
        self.assertFalse(runner.is_fatal_billing_error("HTTP 429 Too Many Requests"))
        self.assertFalse(runner.is_fatal_billing_error("TimeoutError: read timed out"))

    def test_validate_index_result_raises_fatal_on_402(self) -> None:
        with self.assertRaises(runner.FatalAPIError):
            runner.validate_index_result(
                {
                    "count": 0,
                    "filter_report": {
                        "kept_pre_embed": 12,
                        "embed_failures": {
                            "count": 12,
                            "details": [{"error": "Client error '402 Payment Required'"}],
                        },
                    },
                }
            )

        with self.assertRaises(runner.FatalAPIError):
            runner.validate_index_result(
                {
                    "count": 10,
                    "filter_report": {
                        "kept_pre_embed": 12,
                        "event_finalize_failures": {
                            "count": 1,
                            "details": [{"error": "Insufficient credits"}],
                        },
                    },
                }
            )

    def test_validate_index_result_rejects_zero_frame_nonempty_extract(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "empty index"):
            runner.validate_index_result(
                {
                    "count": 0,
                    "filter_report": {
                        "kept_pre_embed": 15,
                        "embed_failures": {
                            "count": 15,
                            "details": [{"error": "503 Service Unavailable"}],
                        },
                    },
                }
            )

    def test_validate_query_result_handles_402_and_planner_unavailable(self) -> None:
        with self.assertRaises(runner.FatalAPIError):
            runner.validate_query_result(
                {
                    "termination_reason": "planner_unavailable",
                    "reason": "HTTPStatusError: Client error '402 Payment Required'",
                    "action_history": [],
                }
            )

        with self.assertRaisesRegex(RuntimeError, "planner_unavailable"):
            runner.validate_query_result(
                {
                    "termination_reason": "planner_unavailable",
                    "reason": "ConnectError: connection reset",
                    "action_history": [],
                }
            )

        # Normal insufficient evidence without transport/billing failure should pass.
        runner.validate_query_result(
            {
                "termination_reason": "planner_answer",
                "reason": "No matching visual evidence found.",
                "action_history": [],
            }
        )

    def test_async_main_aborts_cleanly_on_fatal_billing_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            video = root / "demo.mp4"
            video.write_bytes(b"fake")
            anno = root / "anno.json"
            anno.write_text(
                json.dumps(
                    [
                        {
                            "id": 483,
                            "task": "ASI",
                            "video": "demo.mp4",
                            "realtime": 10.0,
                            "question": "What happened?",
                            "options": ["A opt", "B opt"],
                            "gt": 0,
                        }
                    ]
                ),
                encoding="utf-8",
            )
            out = root / "out.jsonl"

            async def fake_run_sample(item, args):
                raise runner.FatalAPIError("402 Payment Required")

            args = SimpleNamespace(
                anno=anno,
                video_root=root,
                tasks=["ASI"],
                sample_ids=[483],
                max_videos=10,
                max_samples=None,
                output=out,
                resume=True,
                tmp_dir=root / "work",
                keep_clips=False,
                seed=0,
                fps=None,
                max_frames=None,
                index_timeout=60.0,
                query_timeout=60.0,
                verbose=False,
            )

            with mock.patch.object(runner, "run_sample", fake_run_sample):
                rc = asyncio.run(runner.async_main(args))

            self.assertEqual(rc, 42)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
