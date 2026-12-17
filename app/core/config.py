from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "LLM Inference Gateway"
    app_env: str = "development"
    log_level: str = "INFO"

    # --- vLLM backend (self-hosted) ─────────────────────────────────────────
    vllm_base_url: str = ""
    vllm_model: str = "meta-llama/Llama-3-8b-instruct"

    # --- Groq cloud fallback ─────────────────────────────────────────────────
    groq_api_key: str = ""
    groq_model_fast: str = "openai/gpt-oss-20b"
    groq_model_balanced: str = "openai/gpt-oss-120b"

    # --- Redis ───────────────────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"
    cache_ttl_seconds: int = 300

    # --- Admin & Metrics auth ────────────────────────────────────────────────
    admin_api_key: str = ""
    metrics_api_key: str = ""

    # --- Security / HTTP hardening ───────────────────────────────────────────
    max_request_body_bytes: int = 131_072   # 128 KB
    cors_origins: str = ""                  # comma-separated; empty = CORS disabled

    # --- Concurrency / queue ─────────────────────────────────────────────────
    replica_count: int = 1              # number of gateway replicas behind LB
    max_concurrent_requests: int = 10   # cluster-wide simultaneous LLM calls
    max_queue_depth: int = 50           # cluster-wide max waiting requests
    request_timeout_seconds: float = 60.0

    # --- Token rate limiting ─────────────────────────────────────────────────
    token_budget_per_key: int = 100_000
    rate_limit_window_seconds: int = 86_400
    token_budget_warn_threshold: float = 0.80

    # --- Public Render demo ──────────────────────────────────────────────────
    demo_api_key: str = ""
    demo_token_budget: int = 10_000
    demo_max_tokens: int = 256
    demo_rpm_limit: int = 10

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
