from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from vam.event_stream import render_event_stream_markdown, save_event_stream_markdown


class EventStreamMarkdownTests(unittest.TestCase):
    def setUp(self) -> None:
        self.created_at = datetime(2026, 8, 20, 12, 34, 56, tzinfo=timezone.utc)
        self.events = [
            {"type": "user_text", "text": "Where is the cup?"},
            {"type": "tool_use", "tool": "retrieve", "input": {"question": "cup"}},
            {
                "type": "tool_result",
                "tool": "inspect",
                "result": {
                    "image": "data:image/jpeg;base64,AAAA",
                    "count": 1,
                    "metadata": {
                        "embedding_model": "jina-clip",
                        "embedding_similarity_threshold": 0.5,
                        "chunks": [
                            {
                                "text": "fox appears",
                                "emb_b16": "VERY-LARGE-BASE64-VECTOR",
                                "image_embedding": [0.1, 0.2, 0.3],
                            }
                        ],
                    },
                },
            },
            {"type": "final", "text": "The cup is on the table.", "result": {"answer": "The cup is on the table."}},
        ]

    def test_render_is_readable_and_omits_data_uris(self) -> None:
        markdown = render_event_stream_markdown(
            self.events,
            request="Where is the cup?",
            created_at=self.created_at,
        )

        self.assertIn("# VAM Event Stream", markdown)
        self.assertIn("## Request", markdown)
        self.assertIn("## Final Answer", markdown)
        self.assertIn("### 2. `tool_use`", markdown)
        self.assertIn('"question": "cup"', markdown)
        self.assertIn("[omitted data URI: image/jpeg", markdown)
        self.assertNotIn("data:image/jpeg;base64,AAAA", markdown)
        self.assertNotIn("emb_b16", markdown)
        self.assertNotIn("VERY-LARGE-BASE64-VECTOR", markdown)
        self.assertNotIn("image_embedding", markdown)
        self.assertNotIn("0.1", markdown)
        self.assertIn('"embedding_model": "jina-clip"', markdown)
        self.assertIn('"embedding_similarity_threshold": 0.5', markdown)

    def test_save_accepts_a_directory_and_uses_timestamped_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output = save_event_stream_markdown(
                self.events,
                destination=tmp_dir,
                request="Where is the cup?",
                created_at=self.created_at,
            )

            self.assertEqual(output.name, "event-stream-20260820-123456-000000.md")
            self.assertTrue(output.is_file())
            self.assertIn("The cup is on the table.", output.read_text(encoding="utf-8"))

    def test_save_accepts_an_explicit_markdown_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "nested" / "session.md"
            output = save_event_stream_markdown(
                [],
                destination=target,
                created_at=self.created_at,
            )

            self.assertEqual(output, target)
            self.assertIn("_No events were recorded._", target.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
