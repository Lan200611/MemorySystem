from __future__ import annotations

import importlib
import json
import sys
from collections.abc import Iterable
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, List, Tuple


def _as_iterable(value: Any, *, label: str) -> Iterable[Any]:
    if isinstance(value, (str, bytes, bytearray)):
        raise ValueError(f"{label} must not be a string/bytes value")
    if hasattr(value, "tolist"):
        value = value.tolist()
    try:
        return iter(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be iterable") from exc


def _coerce_embeddings(value: Any) -> Tuple[List[List[float]], int]:
    embeddings: List[List[float]] = []
    dim: int | None = None
    for index, vector in enumerate(_as_iterable(value, label="embedding function return")):
        coerced = [float(item) for item in _as_iterable(vector, label=f"embedding at index {index}")]
        if dim is None:
            dim = len(coerced)
        elif len(coerced) != dim:
            raise ValueError(f"embedding dim mismatch in worker output: dims include {dim} and {len(coerced)}")
        embeddings.append(coerced)

    return embeddings, int(dim or 0)


def main() -> int:
    try:
        # The worker script lives under vam/vision, while user-provided wrapper
        # modules commonly live in the directory where VAM was launched.
        sys.path.insert(0, str(Path.cwd()))
        request = json.load(sys.stdin)
        module_name = str(request.get("module") or "").strip()
        function_name = str(request.get("function") or "").strip()
        inputs = request.get("inputs")

        if not module_name:
            raise ValueError("missing embedding module")
        if not function_name:
            raise ValueError("missing embedding function")
        if not isinstance(inputs, list):
            raise ValueError("inputs must be a list")

        with redirect_stdout(sys.stderr):
            module = importlib.import_module(module_name)
            function = getattr(module, function_name, None)
            if function is None or not callable(function):
                raise AttributeError(f"{module_name}.{function_name} is not callable")
            raw_embeddings = function(inputs)
        embeddings, dim = _coerce_embeddings(raw_embeddings)
        if len(embeddings) != len(inputs):
            raise ValueError(f"embedding count mismatch: inputs={len(inputs)} embeddings={len(embeddings)}")

        json.dump({"embeddings": embeddings, "dim": dim}, sys.stdout)
        sys.stdout.write("\n")
        return 0
    except Exception as exc:
        print(f"local embedding worker failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
