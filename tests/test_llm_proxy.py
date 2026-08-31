from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import httpx

import vam.config as config_module
from vam.llm.openrouter import OpenRouterEmbeddingsClient
from vam.llm_proxy import (
    EmbeddingPayloadError,
    _build_gemini_embeddings_request,
    _embedding_provider,
    _gemini_embedding_model,
    _gemini_retry_delay_seconds,
    _gemini_embeddings_to_openai,
    _google_retry_after_seconds,
    _normalize_openrouter_embeddings_payload,
    _openrouter_embedding_base_url,
    _openrouter_embedding_headers,
)


class GeminiEmbeddingProxyTests(unittest.TestCase):
    def test_openrouter_preview_model_maps_to_native_stable_model(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            model = _gemini_embedding_model(
                {"model": "google/gemini-embedding-2-preview"}
            )
        self.assertEqual(model, "gemini-embedding-2")

    def test_environment_model_override_takes_priority(self) -> None:
        with patch.dict(
            os.environ,
            {"GEMINI_EMBEDDING_MODEL": "models/gemini-embedding-2"},
            clear=True,
        ):
            model = _gemini_embedding_model({"model": "ignored-model"})
        self.assertEqual(model, "gemini-embedding-2")

    def test_text_batch_is_kept_as_separate_embeddings(self) -> None:
        payload = {
            "model": "google/gemini-embedding-2-preview",
            "input": ["fox", "bear"],
            "input_type": "search_query",
            "dimensions": 768,
        }
        with patch.dict(os.environ, {}, clear=True):
            model, request = _build_gemini_embeddings_request(payload)

        self.assertEqual(model, "gemini-embedding-2")
        self.assertEqual(len(request["requests"]), 2)
        self.assertEqual(
            request["requests"][0]["content"]["parts"][0]["text"],
            "task: search result | query: fox",
        )
        self.assertEqual(
            request["requests"][0]["embedContentConfig"],
            {"outputDimensionality": 768},
        )
        self.assertNotIn("taskType", request["requests"][0])

    def test_document_text_uses_embedding_2_document_prefix(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            _, request = _build_gemini_embeddings_request(
                {
                    "model": "gemini-embedding-2",
                    "input": "a kitchen event",
                    "input_type": "search_document",
                }
            )
        text = request["requests"][0]["content"]["parts"][0]["text"]
        self.assertEqual(text, "title: none | text: a kitchen event")

    def test_image_batch_converts_each_data_uri_to_inline_data(self) -> None:
        payload = {
            "model": "google/gemini-embedding-2-preview",
            "input": [
                {
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/jpeg;base64,YQ=="},
                        }
                    ]
                },
                {
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,Yg=="},
                        }
                    ]
                },
            ],
        }
        with patch.dict(os.environ, {}, clear=True):
            _, request = _build_gemini_embeddings_request(payload)

        self.assertEqual(len(request["requests"]), 2)
        first = request["requests"][0]["content"]["parts"][0]["inline_data"]
        second = request["requests"][1]["content"]["parts"][0]["inline_data"]
        self.assertEqual(first, {"mime_type": "image/jpeg", "data": "YQ=="})
        self.assertEqual(second, {"mime_type": "image/png", "data": "Yg=="})

    def test_remote_image_url_is_rejected(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(EmbeddingPayloadError, "data URI"):
                _build_gemini_embeddings_request(
                    {
                        "input": [
                            {
                                "content": [
                                    {
                                        "type": "image_url",
                                        "image_url": {"url": "https://example.com/a.jpg"},
                                    }
                                ]
                            }
                        ]
                    }
                )

    def test_google_response_is_translated_to_openai_shape(self) -> None:
        translated = _gemini_embeddings_to_openai(
            {
                "embeddings": [
                    {"values": [0.1, 0.2]},
                    {"values": [0.3, 0.4]},
                ],
                "usageMetadata": {"promptTokenCount": 7, "totalTokenCount": 7},
            },
            requested_model="gemini-embedding-2",
            expected_count=2,
        )
        self.assertEqual(translated["object"], "list")
        self.assertEqual(translated["data"][0]["index"], 0)
        self.assertEqual(translated["data"][1]["embedding"], [0.3, 0.4])
        self.assertEqual(translated["usage"]["prompt_tokens"], 7)

    def test_google_provider_alias(self) -> None:
        with patch.dict(os.environ, {"EMBEDDING_PROXY_PROVIDER": "gemini"}, clear=True):
            self.assertEqual(_embedding_provider(), "google")

    def test_openrouter_provider_is_not_generic_upstream_alias(self) -> None:
        with patch.dict(
            os.environ, {"EMBEDDING_PROXY_PROVIDER": "openrouter"}, clear=True
        ):
            self.assertEqual(_embedding_provider(), "openrouter")

    def test_openrouter_embedding_config_is_independent_from_local_proxy(self) -> None:
        with patch.dict(
            os.environ,
            {
                "OPENROUTER_BASE_URL": "http://127.0.0.1:8012/v1",
                "OPENROUTER_EMBEDDING_BASE_URL": "https://openrouter.example/v1",
            },
            clear=True,
        ):
            self.assertEqual(
                _openrouter_embedding_base_url(), "https://openrouter.example/v1"
            )

    def test_openrouter_payload_preserves_multimodal_fields(self) -> None:
        payload = {
            "model": "ignored/model",
            "input": [{"content": [{"type": "image_url", "image_url": {"url": "x"}}]}],
            "input_type": "search_document",
            "dimensions": 3072,
        }
        with patch.dict(
            os.environ,
            {"OPENROUTER_EMBEDDING_MODEL": "google/gemini-embedding-2"},
            clear=True,
        ):
            normalized = _normalize_openrouter_embeddings_payload(payload)
        self.assertEqual(normalized["model"], "google/gemini-embedding-2")
        self.assertEqual(normalized["input"], payload["input"])
        self.assertEqual(normalized["input_type"], "search_document")
        self.assertEqual(normalized["dimensions"], 3072)
        self.assertEqual(normalized["encoding_format"], "float")

    def test_openrouter_headers_require_openrouter_key(self) -> None:
        with patch.dict(os.environ, {"OPENAIHUB_API_KEY": "not-openrouter"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "OPENROUTER_API_KEY"):
                _openrouter_embedding_headers()

    def test_retry_after_header_is_respected(self) -> None:
        response = httpx.Response(429, headers={"Retry-After": "17"})
        self.assertEqual(_google_retry_after_seconds(response), 17.0)

    def test_google_retry_info_body_is_respected(self) -> None:
        response = httpx.Response(
            429,
            json={
                "error": {
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.RetryInfo",
                            "retryDelay": "12.5s",
                        }
                    ]
                }
            },
        )
        self.assertEqual(_google_retry_after_seconds(response), 12.5)

    def test_retry_delay_never_undercuts_server_delay(self) -> None:
        response = httpx.Response(429, headers={"Retry-After": "30"})
        with patch.dict(
            os.environ,
            {
                "GEMINI_EMBEDDING_BACKOFF_BASE_S": "1",
                "GEMINI_EMBEDDING_BACKOFF_MAX_S": "5",
            },
            clear=False,
        ):
            self.assertGreaterEqual(_gemini_retry_delay_seconds(response, 0), 30.0)


class OpenRouterEmbeddingClientTests(unittest.TestCase):
    def tearDown(self) -> None:
        config_module._settings = None

    def test_dedicated_embedding_url_overrides_chat_proxy_url(self) -> None:
        with patch.dict(
            os.environ,
            {
                "OPENROUTER_API_KEY": "test-key",
                "OPENROUTER_BASE_URL": "http://127.0.0.1:8012/v1",
                "OPENROUTER_EMBEDDING_BASE_URL": "https://openrouter.example/v1",
            },
            clear=False,
        ):
            config_module._settings = None
            client = OpenRouterEmbeddingsClient()
            with patch("vam.llm.openrouter.httpx.post") as post:
                response = post.return_value
                response.raise_for_status.return_value = None
                response.json.return_value = {"data": []}
                client._post({"model": "google/gemini-embedding-2", "input": "x"})

        self.assertEqual(post.call_args.args[0], "https://openrouter.example/v1/embeddings")


if __name__ == "__main__":
    unittest.main()
