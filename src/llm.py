"""Language model access, kept behind one door.

No agent imports a vendor SDK. They ask for a chat model and get whichever
provider .env names, which is what makes the provider a configuration choice
rather than a rewrite.
"""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from functools import lru_cache
from typing import Any, Type, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from .config import LLMSettings, get_settings  # noqa: F401  (LLMSettings is re-exported)

ModelT = TypeVar("ModelT", bound=BaseModel)

MISSING_KEY_MESSAGE = (
    "The AI analysis service is not configured. Copy .env.example to .env, add your "
    "provider API key and restart the app. The dashboard's standard analytics work "
    "without it."
)

UNAVAILABLE_MESSAGE = (
    "The AI analysis service is currently unavailable. The dashboard's standard "
    "analytics are still available."
)

BUSY_MESSAGE = (
    "The AI analysis service is busy and turned requests away. The report below was "
    "produced by the built-in business rules instead. Try again in a few minutes for "
    "the full multi-agent analysis."
)

PACKAGE_BY_PROVIDER = {
    "google": "langchain-google-genai",
    "openai": "langchain-openai",
    "anthropic": "langchain-anthropic",
    "ollama": "langchain-ollama",
}


class LLMConfigurationError(RuntimeError):
    """The model provider is missing, misconfigured or unreachable."""


def _import_chat_class(provider: str):
    try:
        if provider == "google":
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI
        if provider == "openai":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI
        if provider == "anthropic":
            from langchain_anthropic import ChatAnthropic

            return ChatAnthropic
        if provider == "ollama":
            from langchain_ollama import ChatOllama

            return ChatOllama
    except ImportError as error:
        raise LLMConfigurationError(
            f"The {provider} integration is not installed. "
            f"Run: pip install {PACKAGE_BY_PROVIDER[provider]}"
        ) from error

    raise LLMConfigurationError(
        f"Unknown LLM provider '{provider}'. Use google, openai, anthropic or ollama."
    )


def build_chat_model(settings: LLMSettings | None = None) -> BaseChatModel:
    settings = settings or get_settings().llm
    if not settings.is_configured:
        raise LLMConfigurationError(MISSING_KEY_MESSAGE)

    chat_class = _import_chat_class(settings.provider)
    kwargs: dict[str, Any] = {"model": settings.model, "temperature": settings.temperature}
    if settings.provider != "ollama":
        # The client keeps a small retry of its own. Those attempts bypass the
        # rate limiter, which is untidy, but they clear transient network errors
        # in a second where routing them through the limiter's quota-sized
        # backoff costs half a minute each. Pacing already prevents the quota
        # breaches; this only handles the failures pacing cannot.
        kwargs["max_retries"] = settings.max_retries
    if settings.base_url and settings.provider in ("openai", "ollama"):
        kwargs["base_url"] = settings.base_url
    return chat_class(**kwargs)


@lru_cache(maxsize=4)
def _cached_chat_model(provider: str, model: str, temperature: float, base_url: str) -> BaseChatModel:
    return build_chat_model(
        LLMSettings(provider=provider, model=model, temperature=temperature, base_url=base_url)
    )


def get_chat_model(settings: LLMSettings | None = None) -> BaseChatModel:
    """The shared chat model for this process, built once per configuration."""
    settings = settings or get_settings().llm
    return _cached_chat_model(
        settings.provider, settings.model, settings.temperature, settings.base_url
    )


def llm_available() -> bool:
    """Whether the AI layer can run at all, without raising if it cannot."""
    try:
        get_chat_model()
    except LLMConfigurationError:
        return False
    except Exception:  # noqa: BLE001 - any provider failure means unavailable
        return False
    return True


def structured(model: BaseChatModel, schema: Type[ModelT]):
    return model.with_structured_output(schema)


RATE_LIMIT_MARKERS = ("ratelimit", "rate limit", "resource_exhausted", "resourceexhausted", "429", "quota")


def is_rate_limited(error: Exception) -> bool:
    haystack = f"{type(error).__name__} {error}".lower()
    return any(marker in haystack for marker in RATE_LIMIT_MARKERS)


def friendly_error(error: Exception, who: str) -> str:
    """Turn a provider exception into something a business user can act on.

    A class name like GoogleRateLimitError tells the reader nothing and looks like
    a crash. What they need to know is whether to wait and retry or to check their
    configuration.
    """
    if is_rate_limited(error):
        return BUSY_MESSAGE
    return f"{who} could not complete its analysis. {UNAVAILABLE_MESSAGE}"


RETRY_HINT = re.compile(r"retry(?:\s+in|Delay[\"']?\s*:\s*[\"']?)\s*([0-9]+(?:\.[0-9]+)?)s", re.I)
MAX_BACKOFF_SECONDS = 75.0


def retry_delay_for(error: Exception, fallback: float) -> float:
    """How long to wait before retrying a rate-limited call.

    Providers usually say exactly how long their window has left to run - Gemini
    returns 'Please retry in 34.2s'. Guessing with a doubling delay either waits
    too long or, worse, retries into the same closed window and burns another
    attempt. Using the number they give converges immediately.
    """
    match = RETRY_HINT.search(str(error))
    if match:
        try:
            return min(float(match.group(1)) + 1.0, MAX_BACKOFF_SECONDS)
        except ValueError:
            pass
    return min(fallback, MAX_BACKOFF_SECONDS)


class RequestRateLimiter:
    """A process-wide cap on how fast model calls may leave the application.

    Retrying after a rejection is not enough on its own. Four analyst agents run
    concurrently, so when they collide with a per-minute quota they all back off
    and all retry together, colliding again - a full analysis was taking twenty
    minutes and still coming back incomplete.

    Pacing the calls at the source means the quota is never exceeded in the first
    place. The default sits just under a free Gemini key's allowance of twenty a
    minute; raise it with LLM_MAX_REQUESTS_PER_MINUTE, or set it to 0 to disable
    the limiter entirely on a paid key.
    """

    def __init__(self, max_per_minute: int) -> None:
        self.max_per_minute = max_per_minute
        self._recent: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        if self.max_per_minute <= 0:
            return
        while True:
            with self._lock:
                now = time.monotonic()
                while self._recent and now - self._recent[0] >= 60.0:
                    self._recent.popleft()
                if len(self._recent) < self.max_per_minute:
                    self._recent.append(now)
                    return
                wait = 60.0 - (now - self._recent[0]) + 0.05
            time.sleep(max(wait, 0.05))


@lru_cache(maxsize=1)
def get_rate_limiter() -> RequestRateLimiter:
    return RequestRateLimiter(get_settings().llm.max_requests_per_minute)


def invoke_with_backoff(call, attempts: int | None = None, base_delay: float = 8.0):
    """Run a model call, paced against the provider's quota and retried if refused.

    The limiter stops the burst; the retry handles the case where the quota is
    tighter than configured, or shared with something else using the same key.
    """
    limiter = get_rate_limiter()
    attempts = attempts if attempts is not None else max(2, get_settings().llm.max_retries + 3)
    last_error: Exception | None = None
    for attempt in range(attempts):
        limiter.acquire()
        try:
            return call()
        except Exception as error:  # noqa: BLE001 - re-raised below if not retryable
            last_error = error
            if not is_rate_limited(error) or attempt == attempts - 1:
                raise
            time.sleep(retry_delay_for(error, base_delay * (2**attempt)))
    raise last_error  # pragma: no cover - loop always returns or raises


def message_text(message: BaseMessage | Any) -> str:
    """Flatten a model reply to plain text.

    Recent LangChain versions return content as a list of typed blocks for some
    providers and a bare string for others; agents should not have to care which.
    """
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content)
