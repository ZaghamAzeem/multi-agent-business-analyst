"""Shared plumbing for the analysis tools."""

from __future__ import annotations

import json
from typing import Any

from .context import active_context, record

MAX_RESULT_CHARS = 12_000
EXAMPLE_KEY_COUNT = 3


def _example_keys(prefix: str) -> list[str]:
    """A few of the metric keys this result just recorded.

    Models are good at copying a demonstrated format and less good at inferring
    one from a description, so each result shows real keys from its own payload.
    That alone removes most of the near-miss citations the verifier would
    otherwise have to reject.
    """
    context = active_context()
    keys = [key for key in context.ledger.values if key.startswith(f"{prefix}.")]
    if len(keys) <= EXAMPLE_KEY_COUNT:
        return keys
    # Spread the examples across the payload rather than taking the first few,
    # which are usually all from the same row.
    step = max(1, len(keys) // EXAMPLE_KEY_COUNT)
    return keys[::step][:EXAMPLE_KEY_COUNT]


def emit(prefix: str, payload: Any) -> str:
    """Record a result in the metric ledger and return it as JSON for the model.

    Tool results have to reach the model as text. Serialising here - rather than
    letting each provider stringify a dict its own way - keeps what the model
    reads identical to what the ledger recorded, which is what makes a later
    verification check meaningful.
    """
    record(prefix, payload)
    text = json.dumps(
        {
            "metric_prefix": prefix,
            "example_metric_keys": _example_keys(prefix),
            "result": payload,
        },
        default=str,
    )
    if len(text) > MAX_RESULT_CHARS:
        text = text[:MAX_RESULT_CHARS] + '... (truncated; ask for a smaller top_n)"}'
    return text


def no_data(prefix: str, reason: str) -> str:
    return emit(prefix, {"available": False, "reason": reason})
