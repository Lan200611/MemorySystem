from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path
from typing import Any, List, Protocol, Tuple

from vam.config import get_settings


class VisionBackend(Protocol):
    name: str

    def embed_text(self, text: str, *, instruction: str) -> Tuple[List[float], int]: ...
    def embed_texts_batch(
        self, texts: List[str], *, instruction: str, batch_size: int
    ) -> Tuple[List[List[float]], int]: ...
    def embed_image_base64(self, image_base64_or_data_uri: str, *, instruction: str) -> Tuple[List[float], int]: ...
    def embed_images_base64_batch(
        self, images_base64_or_data_uris: List[str], *, instruction: str, batch_size: int
    ) -> Tuple[List[List[float]], int]: ...


class OpenRouterGeminiBackend:
    name = "gemini"

    def embed_text(self, text: str, *, instruction: str) -> Tuple[List[float], int]:
        from vam.llm.openrouter import OpenRouterEmbeddingsClient
        client = OpenRouterEmbeddingsClient()
        return client.generate_text_embeddings([text], input_type="search_query" if "query" in instruction.lower() else "search_document")

    def embed_texts_batch(self, texts: List[str], *, instruction: str, batch_size: int) -> Tuple[List[List[float]], int]:
        from ..llm.openrouter import OpenRouterEmbeddingsClient
        client = OpenRouterEmbeddingsClient()
        return client.generate_text_embeddings(texts, input_type="search_query" if "query" in instruction.lower() else "search_document")

    def embed_image_base64(self, image_base64_or_data_uri: str, *, instruction: str) -> Tuple[List[float], int]:
        from ..llm.openrouter import OpenRouterEmbeddingsClient
        client = OpenRouterEmbeddingsClient()
        return client.generate_image_embeddings([image_base64_or_data_uri])

    def embed_images_base64_batch(
        self, images_base64_or_data_uris: List[str], *, instruction: str, batch_size: int
    ) -> Tuple[List[List[float]], int]:
        from ..llm.openrouter import OpenRouterEmbeddingsClient
        client = OpenRouterEmbeddingsClient()
        return client.generate_image_embeddings(images_base64_or_data_uris)


class LocalPythonEmbeddingBackend:
    name = "jina_clip_python"

    def embed_text(self, text: str, *, instruction: str) -> Tuple[List[float], int]:
        embeddings, dim = self.embed_texts_batch([text], instruction=instruction, batch_size=1)
        return embeddings[0], dim

    def embed_texts_batch(self, texts: List[str], *, instruction: str, batch_size: int) -> Tuple[List[List[float]], int]:
        cfg = get_settings()
        return self._call_worker(inputs=texts, function_name=cfg.local_embedding_text_function, mode="text")

    def embed_image_base64(self, image_base64_or_data_uri: str, *, instruction: str) -> Tuple[List[float], int]:
        embeddings, dim = self.embed_images_base64_batch([image_base64_or_data_uri], instruction=instruction, batch_size=1)
        return embeddings[0], dim

    def embed_images_base64_batch(
        self, images_base64_or_data_uris: List[str], *, instruction: str, batch_size: int
    ) -> Tuple[List[List[float]], int]:
        cfg = get_settings()
        return self._call_worker(inputs=images_base64_or_data_uris, function_name=cfg.local_embedding_image_function, mode="image")

    def _call_worker(self, *, inputs: List[str], function_name: str, mode: str) -> Tuple[List[List[float]], int]:
        cfg = get_settings()
        if not inputs:
            return [], int(cfg.local_embedding_dimensions or 0)

        module_name = str(cfg.local_embedding_module or "").strip()
        function_name = str(function_name or "").strip()
        if not module_name:
            raise RuntimeError("LOCAL_EMBEDDING_MODULE is required when EMBEDDING_BACKEND=jina_clip_python")
        if not function_name:
            raise RuntimeError(f"LOCAL_EMBEDDING_{mode.upper()}_FUNCTION is required when EMBEDDING_BACKEND=jina_clip_python")

        python_cmd = shlex.split(str(cfg.local_embedding_python or ""))
        if not python_cmd:
            raise RuntimeError("LOCAL_EMBEDDING_PYTHON is required when EMBEDDING_BACKEND=jina_clip_python")

        worker_path = Path(__file__).with_name("local_embedding_worker.py")
        request = {
            "mode": mode,
            "module": module_name,
            "function": function_name,
            "inputs": inputs,
        }
        try:
            completed = subprocess.run(
                [*python_cmd, str(worker_path)],
                input=json.dumps(request),
                text=True,
                capture_output=True,
                timeout=float(cfg.local_embedding_timeout_s),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"local embedding worker timed out after {cfg.local_embedding_timeout_s}s "
                f"for {module_name}.{function_name} ({mode})"
            ) from exc
        except OSError as exc:
            raise RuntimeError(f"failed to start local embedding worker with LOCAL_EMBEDDING_PYTHON={cfg.local_embedding_python!r}: {exc}") from exc

        if completed.returncode != 0:
            stderr = completed.stderr.strip() or completed.stdout.strip()
            raise RuntimeError(
                f"local embedding worker failed for {module_name}.{function_name} ({mode}) "
                f"with exit code {completed.returncode}: {stderr}"
            )

        try:
            payload: Any = json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"local embedding worker returned invalid JSON: {completed.stdout[:500]}") from exc

        embeddings = payload.get("embeddings") if isinstance(payload, dict) else None
        if not isinstance(embeddings, list):
            raise RuntimeError("local embedding worker response must contain an embeddings list")
        if len(embeddings) != len(inputs):
            raise RuntimeError(f"local embedding count mismatch: inputs={len(inputs)} embeddings={len(embeddings)}")

        vectors: List[List[float]] = []
        dims = set()
        for index, vector in enumerate(embeddings):
            if not isinstance(vector, list):
                raise RuntimeError(f"local embedding at index {index} is not a list")
            coerced = [float(item) for item in vector]
            dims.add(len(coerced))
            vectors.append(coerced)
        if len(dims) > 1:
            raise RuntimeError(f"local embedding dim mismatch in batch: dims={sorted(dims)}")
        dim = int(next(iter(dims), 0))
        expected_dim = int(cfg.local_embedding_dimensions or 0)
        if expected_dim > 0 and dim != expected_dim:
            raise RuntimeError(f"local embedding dim mismatch: expected_dim={expected_dim} actual_dim={dim}")
        return vectors, dim


class DummyBackend:
    name = "dummy"

    def embed_text(self, text: str, *, instruction: str) -> Tuple[List[float], int]:
        return [0.0] * 128, 128

    def embed_texts_batch(self, texts: List[str], *, instruction: str, batch_size: int) -> Tuple[List[List[float]], int]:
        n = len(texts)
        return [[0.0] * 128 for _ in range(n)], 128

    def embed_image_base64(self, image_base64_or_data_uri: str, *, instruction: str) -> Tuple[List[float], int]:
        return [0.0] * 128, 128

    def embed_images_base64_batch(
        self, images_base64_or_data_uris: List[str], *, instruction: str, batch_size: int
    ) -> Tuple[List[List[float]], int]:
        n = len(images_base64_or_data_uris)
        return [[0.0] * 128 for _ in range(n)], 128


def get_backend() -> VisionBackend:
    cfg = get_settings()
    if not cfg.enable_retrieval:
        return DummyBackend()

    backend = str(cfg.embedding_backend or "openrouter").strip().lower()
    if backend in {"openrouter", "gemini"}:
        return OpenRouterGeminiBackend()
    if backend in {"jina_clip_python", "local_python"}:
        return LocalPythonEmbeddingBackend()
    if backend == "dummy":
        return DummyBackend()
    raise RuntimeError(f"unsupported EMBEDDING_BACKEND: {cfg.embedding_backend}")
