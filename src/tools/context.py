"""The execution context shared by the analysis tools.

LangChain tools take JSON-serialisable arguments, so a tool cannot be handed a
dataframe. Instead the workflow opens a context for the run - the filtered order
table plus a ledger - and the tools read the table from there.

The ledger is the reason this module exists. Every number a tool computes is
recorded under a stable key. When an agent later claims 'Electronics margin is
16.6%', the verification agent looks the figure up rather than believing it. That
turns verification into an actual check against the arithmetic instead of a
second model opinion.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterator

import pandas as pd

from ..config import get_settings
from ..data_access import Filters

# Keys that name a row when a tool returns a list of records, so ledger entries
# read as 'by_category.Electronics.margin_pct' rather than 'by_category.0.margin_pct'.
LABEL_KEYS = ("name", "segment", "band", "period", "date", "customer_id", "weekday", "month_name")
MAX_LEDGER_ENTRIES = 4000


def _label_for(record: dict, index: int) -> str:
    for key in LABEL_KEYS:
        value = record.get(key)
        if value not in (None, ""):
            return str(value).replace(" ", "_")
    return str(index)


@dataclass
class MetricLedger:
    """Every figure produced by a tool during one analysis run."""

    values: dict[str, float] = field(default_factory=dict)
    tool_calls: list[dict] = field(default_factory=list)

    def record_payload(self, prefix: str, payload: Any) -> None:
        """Flatten a tool result into dotted metric keys."""
        self._flatten(prefix, payload, depth=0)

    def _flatten(self, prefix: str, payload: Any, depth: int) -> None:
        if depth > 4 or len(self.values) >= MAX_LEDGER_ENTRIES:
            return
        if isinstance(payload, bool):
            return
        if isinstance(payload, (int, float)):
            self.values[prefix] = float(payload)
            return
        if isinstance(payload, dict):
            for key, value in payload.items():
                self._flatten(f"{prefix}.{key}" if prefix else str(key), value, depth + 1)
            return
        if isinstance(payload, list):
            for index, item in enumerate(payload):
                if not isinstance(item, dict):
                    self._flatten(f"{prefix}.{index}", item, depth + 1)
                    continue
                label = _label_for(item, index)
                self._flatten(f"{prefix}.{label}", item, depth + 1)
                # The same row is also recorded by position. Models cite rows both
                # ways - 'segments.High_Value.revenue' and 'segments.0.revenue' -
                # and both genuinely refer to this recorded figure, so accepting
                # each removes a large class of false verification failures
                # without weakening the check on the value itself.
                if label != str(index):
                    self._flatten(f"{prefix}.{index}", item, depth + 1)

    def note_call(self, tool: str, arguments: dict, summary: str) -> None:
        self.tool_calls.append({"tool": tool, "arguments": arguments, "summary": summary})

    def lookup(self, metric: str) -> float | None:
        """Find a metric by exact key, then by a forgiving suffix match.

        Models sometimes quote a key with the tool prefix trimmed. A unique
        suffix match is still an unambiguous reference to one recorded figure, so
        it is accepted; an ambiguous one is not.
        """
        if metric in self.values:
            return self.values[metric]

        normalised = metric.strip().strip(".")
        if normalised in self.values:
            return self.values[normalised]

        suffix_matches = [
            key for key in self.values if key.endswith(f".{normalised}") or key == normalised
        ]
        if len(suffix_matches) == 1:
            return self.values[suffix_matches[0]]

        lowered = normalised.lower().replace(" ", "_")
        loose = [key for key in self.values if key.lower().endswith(lowered)]
        if len(loose) == 1:
            return self.values[loose[0]]

        # Models routinely quote a key with an intermediate level dropped, asking
        # for 'discount_impact.undiscounted_margin_pct' when the recorded key is
        # 'discount_impact.effectiveness.undiscounted_margin_pct'. Anchoring on
        # both ends still identifies one recorded figure unambiguously.
        segments = normalised.split(".")
        if len(segments) >= 2:
            head, leaf = segments[0].lower(), segments[-1].lower()
            bracketed = [
                key
                for key in self.values
                if key.lower().startswith(f"{head}.") and key.lower().endswith(f".{leaf}")
            ]
            if len(bracketed) == 1:
                return self.values[bracketed[0]]
        return None

    def check(self, metric: str, claimed: float, tolerance_pct: float | None = None) -> dict:
        """Compare a claimed figure against the recorded one."""
        tolerance_pct = (
            tolerance_pct if tolerance_pct is not None else get_settings().workflow.tolerance_pct
        )
        actual = self.lookup(metric)
        if actual is None:
            return {"metric": metric, "status": "unsupported", "claimed": claimed, "actual": None}

        scale = max(abs(actual), 1.0)
        difference_pct = abs(claimed - actual) / scale * 100.0
        status = "ok" if difference_pct <= tolerance_pct else "mismatch"
        return {
            "metric": metric,
            "status": status,
            "claimed": claimed,
            "actual": round(actual, 4),
            "difference_pct": round(difference_pct, 2),
        }

    def keys_matching(self, fragment: str, limit: int = 25) -> list[str]:
        fragment = fragment.lower()
        return [key for key in self.values if fragment in key.lower()][:limit]


@dataclass
class AnalysisContext:
    """The data and the ledger for one analysis run."""

    frame: pd.DataFrame
    filters: Filters | None = None
    ledger: MetricLedger = field(default_factory=MetricLedger)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def scope(self) -> str:
        return self.filters.describe() if self.filters else "the whole business, full history"


_active_context: ContextVar[AnalysisContext | None] = ContextVar("analysis_context", default=None)


@contextmanager
def use_context(context: AnalysisContext) -> Iterator[AnalysisContext]:
    """Make a context the active one for the duration of a block."""
    token = _active_context.set(context)
    try:
        yield context
    finally:
        _active_context.reset(token)


def active_context() -> AnalysisContext:
    context = _active_context.get()
    if context is None:
        raise RuntimeError(
            "No analysis context is active. Tools must be called inside use_context()."
        )
    return context


def active_frame() -> pd.DataFrame:
    return active_context().frame


def record(prefix: str, payload: Any) -> Any:
    """Record a tool result in the ledger and hand it straight back.

    Analyst agents run their tool calls concurrently across the graph's parallel
    branches, so the ledger is written under a lock.
    """
    context = _active_context.get()
    if context is not None:
        with context.lock:
            context.ledger.record_payload(prefix, payload)
    return payload
