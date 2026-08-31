from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment/.env."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Visual Agentic Memory"
    app_version: str = "0.1.0"
    websocket_path: str = "/ws/agent"
    
    # Core
    openrouter_api_key: str = ""
    llm_model: str = "google/gemini-3-flash-preview"
    embedding_model: str = "google/gemini-embedding-2"
    
    frame_store_path: str = "data/frame_store.sqlite3"

    # Agent event stream Markdown export
    event_stream_markdown_enabled: bool = False
    event_stream_markdown_dir: str = "data/event_streams"

    # Overrides
    openrouter_model_id: str = ""
    openrouter_model_id_main: str = ""
    openrouter_model_id_light: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    # Optional dedicated endpoint for embeddings. This lets chat requests use a
    # local/OpenAI-compatible proxy while embeddings go directly to OpenRouter.
    openrouter_embedding_base_url: str = ""
    openrouter_embedding_model: str = ""
    openrouter_embedding_dimensions: int = 0

    # Embedding backend selection
    embedding_backend: str = "openrouter"
    local_embedding_dimensions: int = 1024
    local_embedding_python: str = "python"
    local_embedding_module: str = ""
    local_embedding_text_function: str = "embed_texts"
    local_embedding_image_function: str = "embed_images"
    local_embedding_timeout_s: float = 300.0

    enable_retrieval: bool = True

    # Video Processing & Filtering Presets
    video_fps: float = 0.5
    video_max_frames: Optional[int] = None
    video_laplacian_min: float = 20.0
    video_diff_threshold: float = 20.0
    video_ssim_threshold: float = 0.92
    video_hist_threshold: float = 0.0
    video_similarity_threshold: float = 0.88  # For Embedding deduplication
    video_event_threshold: float = 0.80       # Trigger VLM event analysis if similarity < this
    video_event_max_duration_s: float = 300.0

    # Layered memory retention
    memory_recent_window_s: float = 60 * 60.0
    memory_mid_window_s: float = 24 * 60 * 60.0
    memory_recent_min_gap_s: float = 1.0
    memory_mid_min_gap_s: float = 20.0
    memory_long_min_gap_s: float = 120.0
    memory_mid_max_side: int = 768
    memory_long_max_side: int = 512
    memory_mid_jpeg_quality: int = 70
    memory_long_jpeg_quality: int = 45

    # LLM Multi-modal limits
    llm_max_image_size_mb: float = 5.0
    llm_max_image_pixels: int = 1280 * 1280

    # Structured Planner / Inspector output budgets
    llm_planner_max_tokens: int = 1400
    llm_planner_retry_max_tokens: int = 2800
    llm_inspector_max_tokens: int = 768
    llm_inspector_retry_max_tokens: int = 1536
    llm_inspector_timeout_s: float = 90.0
    # Optional provider-specific value such as "low". Empty means omitted.
    llm_reasoning_effort: str = ""

_settings: Optional[Settings] = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
