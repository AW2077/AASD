"""Pomocnicze funkcje do wywołań LLM dla Doradcy i Weryfikatora."""

import logging
import re
import time
from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage

logger = logging.getLogger(__name__)

DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BACKOFF_SECONDS = 1.5

_RATE_LIMIT_MARKERS = ("429", "rate_limit", "rate limit", "tokens per minute", "tpm")
_TOOL_FAILURE_MARKERS = ("tool_use_failed", "failed to parse tool call", "failed_generation", "output_parse_failed")


def _matches(exc: Exception, markers: Sequence[str]) -> bool:
    lowered = f"{type(exc).__name__} {exc}".lower()
    return any(marker in lowered for marker in markers)


def is_transient_error(exc: Exception) -> bool:
    """Czy warto ponowić wywołanie (limit zapytań albo zepsuty JSON)."""
    return _matches(exc, _RATE_LIMIT_MARKERS) or _matches(exc, _TOOL_FAILURE_MARKERS)


def user_facing_error(exc: Exception, activity: str) -> str:
    """Komunikat o błędzie dla studenta."""
    if _matches(exc, _RATE_LIMIT_MARKERS):
        return f"Chwilowo przekroczono limit zapytań do modelu podczas {activity}. Odczekaj chwilę i spróbuj ponownie."
    if _matches(exc, _TOOL_FAILURE_MARKERS):
        return f"Nie udało się poprawnie odczytać odpowiedzi modelu podczas {activity}. Spróbuj ponownie."
    return f"Wystąpił chwilowy problem techniczny podczas {activity}. Spróbuj ponownie za chwilę."


def invoke_structured(
    llm: BaseChatModel,
    schema: type[Any],
    messages: list[BaseMessage],
    *,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
) -> Any:
    """Wywołuje model ze schematem wyjścia, ponawiając przy chwilowych błędach."""
    structured = llm.with_structured_output(schema)
    for attempt in range(1, max_attempts + 1):
        try:
            return structured.invoke(messages)
        except Exception as exc:
            if attempt >= max_attempts or not is_transient_error(exc):
                raise
            delay = backoff_seconds * attempt
            logger.warning("LLM %s: próba %d/%d nieudana (%s), ponawiam za %.1fs", schema.__name__, attempt, max_attempts, exc, delay)
            if delay > 0:
                time.sleep(delay)
    raise RuntimeError("unreachable")  # pragma: no cover


_INLINE_MATH_RE = re.compile(r"\\\((.+?)\\\)", re.DOTALL)
_DISPLAY_MATH_RE = re.compile(r"\\\[(.+?)\\\]", re.DOTALL)


def normalize_math_delimiters(text: str) -> str:
    """Zamienia `\\(x\\)` na `$x$` i `\\[x\\]` na `$$x$$`."""
    text = _DISPLAY_MATH_RE.sub(lambda m: f"$${m.group(1).strip()}$$", text)
    return _INLINE_MATH_RE.sub(lambda m: f"${m.group(1).strip()}$", text)


_WORD_RE = re.compile(r"[0-9A-Za-zÀ-ɏ]+")


def content_words(text: str, min_len: int = 3) -> list[str]:
    """Słowa (małe litery) o długości co najmniej `min_len`."""
    return [w for w in (m.group(0).lower() for m in _WORD_RE.finditer(text)) if len(w) >= min_len]


def quote_found_in(quote: str, sources: Sequence[str], min_overlap: float = 0.8) -> bool:
    """Czy cytat pochodzi z któregoś ze źródeł."""
    words = content_words(quote)
    if len(words) < 3:
        return False
    normalized_quote = " ".join(words)
    for source in sources:
        source_words = content_words(source)
        if normalized_quote in " ".join(source_words):
            return True
        vocabulary = set(source_words)
        if vocabulary and sum(w in vocabulary for w in words) / len(words) >= min_overlap:
            return True
    return False
