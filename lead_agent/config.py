"""Runtime configuration, loaded from environment variables / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODELS = {
    "anthropic": "claude-haiku-5-5",
    "openai": "gpt-4o-mini",
}

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)


class ConfigError(RuntimeError):
    """Raised for missing / invalid configuration (fail fast, before any browsing)."""


def _get(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


@dataclass(frozen=True)
class Settings:
    # LLM
    provider: str
    model: str
    api_key: str
    base_url: str
    temperature: float
    max_output_tokens: int
    llm_retries: int
    # Cost tracking (USD per 1M tokens)
    price_in_per_mtok: float
    price_out_per_mtok: float
    # Bonus search
    tavily_api_key: str
    max_search_lookups: int
    # Browser
    page_timeout_ms: int
    network_idle_timeout_ms: int
    fetch_retries: int
    page_concurrency: int
    user_agent: str
    # Crawl / token budget
    max_subpages: int
    min_pages_target: int
    max_chars_per_page: int
    max_total_chars: int
    min_useful_chars: int
    # Orchestration
    domain_concurrency: int

    @classmethod
    def from_env(cls) -> "Settings":
        provider = _get("LLM_PROVIDER", "anthropic").lower()
        if provider not in DEFAULT_MODELS:
            raise ConfigError(
                f"LLM_PROVIDER must be one of {sorted(DEFAULT_MODELS)}, got '{provider}'"
            )
        if provider == "anthropic":
            api_key = _get("ANTHROPIC_API_KEY") or _get("LLM_API_KEY")
        else:
            api_key = _get("OPENAI_API_KEY") or _get("LLM_API_KEY")

        return cls(
            provider=provider,
            model=_get("LLM_MODEL", DEFAULT_MODELS[provider]),
            api_key=api_key,
            base_url=_get("OPENAI_BASE_URL"),
            temperature=float(_get("LLM_TEMPERATURE", "0")),
            max_output_tokens=int(_get("LLM_MAX_OUTPUT_TOKENS", "2000")),
            llm_retries=int(_get("LLM_RETRIES", "3")),
            price_in_per_mtok=float(_get("PRICE_INPUT_PER_MTOK", "1.0")),
            price_out_per_mtok=float(_get("PRICE_OUTPUT_PER_MTOK", "5.0")),
            tavily_api_key=_get("TAVILY_API_KEY"),
            max_search_lookups=int(_get("MAX_SEARCH_LOOKUPS", "4")),
            page_timeout_ms=int(_get("PAGE_TIMEOUT_MS", "30000")),
            network_idle_timeout_ms=int(_get("NETWORK_IDLE_TIMEOUT_MS", "6000")),
            fetch_retries=int(_get("FETCH_RETRIES", "2")),
            page_concurrency=int(_get("PAGE_CONCURRENCY", "3")),
            user_agent=_get("USER_AGENT", DEFAULT_USER_AGENT),
            max_subpages=int(_get("MAX_SUBPAGES", "5")),
            min_pages_target=int(_get("MIN_PAGES_TARGET", "3")),
            max_chars_per_page=int(_get("MAX_CHARS_PER_PAGE", "8000")),
            max_total_chars=int(_get("MAX_TOTAL_CHARS", "30000")),
            min_useful_chars=int(_get("MIN_USEFUL_CHARS", "200")),
            domain_concurrency=int(_get("DOMAIN_CONCURRENCY", "2")),
        )

    def validate(self) -> None:
        """Fail fast with a clear message if the LLM cannot be called."""
        if not self.api_key:
            key_name = "ANTHROPIC_API_KEY" if self.provider == "anthropic" else "OPENAI_API_KEY"
            raise ConfigError(
                f"{key_name} is not set. Copy .env.example to .env and add your key "
                "(see README.md)."
            )

    @property
    def search_enabled(self) -> bool:
        return bool(self.tavily_api_key)
