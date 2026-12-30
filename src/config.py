"""Configuration for the Multi-Agent Business Analyst.

Every tunable lives here so the rest of the code never reads os.environ directly.
Secrets are read from a local .env file that is never committed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATASET_PATH = DATA_DIR / "business_data.csv"

load_dotenv(PROJECT_ROOT / ".env")

COMPANY_NAME = "NovaMart Retail"
PORTFOLIO_OWNER = "Zagham Azeem"


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class LLMSettings:
    """Model provider settings.

    The provider is deliberately indirect: agents ask for a chat model, they never
    import a vendor SDK, so swapping providers is a one-line change in .env.
    """

    provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "google").lower())
    model: str = field(default_factory=lambda: _env("LLM_MODEL", "gemini-2.5-flash"))
    temperature: float = field(default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.1))
    max_retries: int = field(default_factory=lambda: _env_int("LLM_MAX_RETRIES", 2))
    # Calls are paced so a burst of parallel agents cannot exceed the provider's
    # per-minute quota. A free Gemini key allows 20; 0 disables the limiter.
    max_requests_per_minute: int = field(
        default_factory=lambda: _env_int("LLM_MAX_REQUESTS_PER_MINUTE", 15)
    )
    base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL", ""))

    @property
    def api_key(self) -> str:
        keys = {
            "google": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
            "openai": ("OPENAI_API_KEY",),
            "anthropic": ("ANTHROPIC_API_KEY",),
            "ollama": (),
        }
        for name in keys.get(self.provider, ()):
            value = os.getenv(name)
            if value:
                return value
        return ""

    @property
    def requires_api_key(self) -> bool:
        return self.provider != "ollama"

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key) or not self.requires_api_key


@dataclass(frozen=True)
class WorkflowSettings:
    """Limits that keep the LangGraph workflow bounded and predictable."""

    max_verification_retries: int = field(
        default_factory=lambda: _env_int("MAX_VERIFICATION_RETRIES", 2)
    )
    max_tool_iterations: int = field(default_factory=lambda: _env_int("MAX_TOOL_ITERATIONS", 4))
    tolerance_pct: float = field(default_factory=lambda: _env_float("METRIC_TOLERANCE_PCT", 2.0))


@dataclass(frozen=True)
class AnalysisSettings:
    """Analytical conventions shared by every tool and agent."""

    forecast_horizon_days: int = field(default_factory=lambda: _env_int("FORECAST_HORIZON_DAYS", 14))
    min_history_days: int = field(default_factory=lambda: _env_int("MIN_HISTORY_DAYS", 90))
    comparison_window_days: int = field(
        default_factory=lambda: _env_int("COMPARISON_WINDOW_DAYS", 90)
    )
    top_n: int = field(default_factory=lambda: _env_int("TOP_N", 10))
    high_value_percentile: float = field(
        default_factory=lambda: _env_float("HIGH_VALUE_PERCENTILE", 0.90)
    )
    anomaly_z_threshold: float = field(default_factory=lambda: _env_float("ANOMALY_Z", 2.0))


@dataclass(frozen=True)
class Settings:
    llm: LLMSettings = field(default_factory=LLMSettings)
    workflow: WorkflowSettings = field(default_factory=WorkflowSettings)
    analysis: AnalysisSettings = field(default_factory=AnalysisSettings)
    dataset_path: Path = DATASET_PATH
    company_name: str = COMPANY_NAME


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
