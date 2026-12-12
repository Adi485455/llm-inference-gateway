from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "LLM Inference Gateway"
    app_env: str = "development"
    log_level: str = "INFO"

    # --- vLLM backend (self-hosted) ─────────────────────────────────────────
    vllm_base_url: str = ""                              # e.g. http://localhost:8001/v1
    vllm_model: str = "meta-llama/Llama-3-8b-instruct"

    # --- Groq cloud fallback ─────────────────────────────────────────────────
    groq_api_key: str = ""
    groq_model: str = "llama3-8b-8192"

    # --- Redis ───────────────────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"
    cache_ttl_seconds: int = 300

    # --- Gateway auth ────────────────────────────────────────────────────────
    gateway_api_key: str

    # --- Concurrency / queue ─────────────────────────────────────────────────
    max_concurrent_requests: int = 10   # simultaneous in-flight LLM calls
    max_queue_depth: int = 50           # max waiting requests (backpressure)
    request_timeout_seconds: float = 60.0

    # --- Token rate limiting ─────────────────────────────────────────────────
    # Total tokens a single API key may consume per window
    token_budget_per_key: int = 100_000
    # Window length in seconds (default: 24 h)
    rate_limit_window_seconds: int = 86_400
    # Fraction of budget at which a warning is returned (0.0 – 1.0)
    token_budget_warn_threshold: float = 0.80

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()  # type: ignore[call-arg]
