<p align="center">
  <img src="./img/logo.png" alt="Visual Agentic Memory logo" width="60%" />
</p>

<h1 align="center">Visual Agentic Memory (VAM)</h1>

<p align="center">
  Transforms unconstrained video streams into hierarchical visual memory, supports query-driven agentic retrieval, and grounds answers through visual inspection.
</p>

## Motivation

VAM is designed for settings where relevant evidence is sparse, temporally distant, and difficult to localize with single-pass video reasoning. Rather than repeatedly scanning the full video, VAM performs online indexing into a persistent memory structure and retrieves only the most relevant evidence for downstream reasoning and verification.

<p align="center">
  <img src="./img/teaser.png" alt="Visual Agentic Memory teaser" width="100%" />
</p>

## Key Components

- **Online Indexing with Adaptive Deduplication**: A memory construction pipeline that identifies boundary-sensitive moments under strict online streaming constraints using an adaptive thresholding mechanism.
- **Hierarchical Memory with Parallel Representation**: A structured memory architecture that organizes moments and events across temporal tiers, balancing scalable storage with the preservation of recoverable visual details.
- **Agentic Retrieval for Grounded Reasoning**: A multi-turn retrieval loop in which an MLLM acts as a retrieval agent to search, inspect, and summarize evidence for auditable reasoning over distant events.
- **Training-free End-to-end Framework**: An integrated system that supports streaming perception and long-horizon retrieval using pre-trained multimodal components without task-specific retraining.

## Project Layout

- `vam/video.py`: video indexing pipeline used by both the TUI and the server.
- `vam/retrieval/`: memory store, indexing, search, and persistence.
- `vam/retrieval/react_planner.py`: structured ReAct loop, evidence state, and retrieval/inspection actions.
- `vam/agent.py`: planning and response orchestration.
- `vam/vision/`: embedding client integration.
- `vam/tui.py`: packaged terminal interface.
- `vam/server/`: optional FastAPI and WebSocket entry points.
- `vam/cli.py`: console entry points for `vam-tui` and `vam-server`.

## Requirements

- Python `3.10+`
- FFmpeg installed on the host system

Install FFmpeg before running VAM:

```bash
# macOS
brew install ffmpeg

# Ubuntu / Debian
sudo apt update && sudo apt install -y ffmpeg

# Windows (Chocolatey)
choco install ffmpeg
```

If you do not use Chocolatey on Windows, install FFmpeg manually from [ffmpeg.org](https://ffmpeg.org/download.html).

## Installation

Clone the repository and install the package:

```bash
pip install .
```

This installs the Python dependencies and exposes two console commands:

- `vam-tui`
- `vam-server`

If you prefer `uv`, run the packaged entry points through an ephemeral install:

```bash
uv run --with . --python 3.11 vam-tui
uv run --with . --python 3.11 vam-server
```

## Configuration

Create a local environment file:

```bash
cp .env.example .env
```

Set at least:

- `OPENROUTER_API_KEY`

Common optional variables:

- `LLM_MODEL` default: `google/gemini-3-flash-preview`
- `LLM_PLANNER_MAX_TOKENS` / `LLM_PLANNER_RETRY_MAX_TOKENS` defaults: `1400` / `2800`
- `LLM_INSPECTOR_MAX_TOKENS` / `LLM_INSPECTOR_RETRY_MAX_TOKENS` defaults: `768` / `1536`
- `LLM_INSPECTOR_TIMEOUT_S` default: `90`
- `LLM_REASONING_EFFORT` default: empty; set only when the provider supports it
- `EMBEDDING_MODEL` default: `google/gemini-embedding-2-preview`
- `EMBEDDING_BACKEND` default: `openrouter`
- `VIDEO_FPS` default: `0.5`
- `FRAME_STORE_PATH` default: `data/frame_store.sqlite3`
- `EVENT_STREAM_MARKDOWN_ENABLED` default: `false`; automatically save completed TUI event streams as Markdown
- `EVENT_STREAM_MARKDOWN_DIR` default: `data/event_streams`

### Local Python Embeddings

VAM needs text embeddings and image embeddings in the same vector space. If you have a local Jina CLIP-style model in a separate Python environment, expose two Python functions and let VAM call them through a subprocess.

Example `.env` for a 1024-dimensional `jina_clip` environment:

```env
EMBEDDING_BACKEND=jina_clip_python
LOCAL_EMBEDDING_DIMENSIONS=1024
LOCAL_EMBEDDING_PYTHON=conda run -n jina_clip python
LOCAL_EMBEDDING_MODULE=your_jina_clip_wrapper
LOCAL_EMBEDDING_TEXT_FUNCTION=embed_texts
LOCAL_EMBEDDING_IMAGE_FUNCTION=embed_images
FRAME_STORE_PATH=data/frame_store_jina_clip_1024.sqlite3
```

The wrapper module must be importable by `LOCAL_EMBEDDING_PYTHON` and should provide:

```python
def embed_texts(texts: list[str]) -> list[list[float]]: ...
def embed_images(images: list[str]) -> list[list[float]]: ...  # base64/data URI strings
```

Use a fresh `FRAME_STORE_PATH` when changing embedding backend, model, or dimension. Existing SQLite stores cannot safely mix embeddings from different models, even if the dimensions match; if you see `embedding dim mismatch`, clear/reindex the store or point VAM at a new store file.

### Local API Proxy

VAM sends OpenAI/OpenRouter-compatible requests by default. If your upstream provider uses a slightly different compatible format, run the local proxy and point VAM at it instead of changing the core client code.

Start the proxy in one terminal:

```bash
OPENAIHUB_API_KEY=your_openaihub_key vam-llm-proxy
```

Then configure VAM to send requests to the proxy:

```bash
OPENROUTER_BASE_URL=http://127.0.0.1:8010/v1
OPENROUTER_API_KEY=your_openaihub_key
OPENAIHUB_BASE_URL=https://api.openai-hub.net/v1
```

The proxy accepts `/v1/chat/completions` and `/v1/embeddings`, normalizes the payload, and forwards requests to `OPENAIHUB_BASE_URL`. Use `LLM_PROXY_HOST` and `LLM_PROXY_PORT` to change the listening address; the default is `127.0.0.1:8010`.

## Usage

### Terminal TUI

Start the local terminal interface:

```bash
vam-tui
```

The TUI supports:

- indexing a video from a local path
- asking retrieval questions over stored memory
- generating summaries over selected time ranges
- browsing indexed memory and recent event documents
- saving the latest agent event stream as a readable `.md` file (with optional automatic export)

After an Ask Agent or Summarize Range run, choose **Save Last Event Stream** in
the main menu. Enter either a `.md` file path or a directory; when a directory
is given, VAM creates a timestamped filename. Large inline image `data:` URIs
are represented by compact placeholders, and embedding vectors are omitted so
the Markdown log remains usable.

### Optional API Server

Start the server:

```bash
vam-server
```

Default endpoints:

- HTTP root: `http://localhost:8000/`
- Swagger docs: `http://localhost:8000/docs`
- WebSocket agent: `ws://localhost:8000/ws/agent`

You can override the port with `PORT`:

```bash
PORT=8011 vam-server
```

## Example Queries

After indexing a video, example questions include:

- "What happened right after I left the kitchen?"
- "Find the scene where I was sitting on the sofa but not watching TV."
- "How many times did I pick up a cup?"
- "Summarize the first 30 minutes, focusing on kitchen activity."

Retrieval questions run through a budgeted ReAct loop. Frame embeddings, event
documents, and summary documents produce source-local candidates; they do not
directly set a final `found` value. Visual claims are finalized only from cited
candidates with structured visual observations, and insufficient evidence is
reported explicitly when the planner exhausts its search or inspection budget.

## Notes

- The package requires Python `3.10+`. A system `python3` on macOS may still point to `3.9`, which is not supported.
- FFmpeg is an external system dependency and is not installed by `pyproject.toml`.
- The TUI is the primary interface. The server is optional rather than the core product surface.

## License

This project is released under the [MIT License](LICENSE).
