"""Structured JSON tracing, latency summaries, and configurable token/cost estimators."""

from __future__ import annotations

import json
import math
import re
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .llm import redact_secrets

PIPELINE_STAGES = ("retrieve", "llm_select", "grounding_audit", "pdf_render")
EVAL_STAGES = ("fact_audit", "geo_classification", "overlap_window", "hybrid_retrieval", "contract_detection")
VALID_SPAN_STATUSES = frozenset({"ok", "error", "skipped"})
_REQUIRED_SPAN_KEYS = ("trace_id", "span_id", "name", "duration_ms", "status", "attrs")
_LOCAL_PATH_RE = re.compile(r"(?:(?<![A-Za-z0-9_])[A-Za-z]:\\|(?<![A-Za-z0-9_])[A-Za-z]:/|/home/|/Users/)")

# Configurable reference pricing in USD per 1,000 tokens: (input_per_1k, output_per_1k).
DEFAULT_PRICING_PER_1K: dict[str, tuple[float, float]] = {
    "offline-deterministic": (0.0, 0.0),
    "openai-compatible": (0.00015, 0.00060),
    "gemini": (0.00010, 0.00040),
}


@dataclass(frozen=True)
class Span:
    """Single structured trace span representing one pipeline stage execution."""

    trace_id: str
    span_id: str
    name: str
    duration_ms: float
    status: str
    attrs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize span into a plain JSON-compatible dictionary."""
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "name": self.name,
            "duration_ms": round(self.duration_ms, 4),
            "status": self.status,
            "attrs": dict(self.attrs),
        }

    def to_json(self) -> str:
        """Serialize span as a single compact JSON line."""
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)


def _new_id(length: int = 16) -> str:
    return uuid.uuid4().hex[:length]


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically using a ~4 characters/token heuristic."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 4))


def estimate_cost_usd(
    provider: str,
    input_tokens: int,
    output_tokens: int,
    pricing_table: dict[str, tuple[float, float]] | None = None,
) -> float:
    """Compute estimated USD cost for a provider from a configurable per-1K-token table."""
    table = pricing_table if pricing_table is not None else DEFAULT_PRICING_PER_1K
    if provider not in table:
        raise KeyError(f"Unknown provider pricing key: '{provider}'")
    in_rate, out_rate = table[provider]
    cost = (max(0, input_tokens) / 1000.0) * in_rate + (max(0, output_tokens) / 1000.0) * out_rate
    return round(cost, 8)


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0..100) over a non-empty float list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (max(0.0, min(100.0, pct)) / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    weight = rank - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def summarize_latencies(values_ms: list[float]) -> dict[str, float]:
    """Return count, min, p50, p95, max, and mean latency metrics in milliseconds."""
    if not values_ms:
        return {"count": 0.0, "min_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0, "mean_ms": 0.0}
    return {
        "count": float(len(values_ms)),
        "min_ms": round(min(values_ms), 4),
        "p50_ms": round(percentile(values_ms, 50.0), 4),
        "p95_ms": round(percentile(values_ms, 95.0), 4),
        "max_ms": round(max(values_ms), 4),
        "mean_ms": round(sum(values_ms) / len(values_ms), 4),
    }


class Tracer:
    """Lightweight JSON span recorder supporting in-memory list, callback sink, and JSONL output."""

    def __init__(
        self,
        trace_id: str | None = None,
        sink: Callable[[dict[str, Any]], None] | None = None,
        jsonl_path: Path | None = None,
        spans: list[dict[str, Any]] | None = None,
    ) -> None:
        self.trace_id = trace_id or _new_id(24)
        self._sink = sink
        self._jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        self.spans: list[dict[str, Any]] = spans if spans is not None else []

    def emit(self, span: Span) -> dict[str, Any]:
        """Record a completed span to memory, optional callback sink, and optional JSONL file."""
        payload = span.to_dict()
        self.spans.append(payload)
        if self._sink is not None:
            self._sink(payload)
        if self._jsonl_path is not None:
            self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with self._jsonl_path.open("a", encoding="utf-8") as handle:
                handle.write(span.to_json() + "\n")
        return payload

    @contextmanager
    def span(self, name: str, attrs: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
        """Time a pipeline step and emit a structured JSON span on exit (including errors)."""
        span_attrs: dict[str, Any] = dict(attrs) if attrs else {}
        status = "ok"
        started = time.perf_counter()
        try:
            yield span_attrs
        except Exception as exc:
            status = "error"
            span_attrs["error_type"] = type(exc).__name__
            raise
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            final_status = str(span_attrs.pop("_status", status))
            self.emit(Span(self.trace_id, _new_id(16), name, elapsed_ms, final_status, span_attrs))

    def to_jsonl(self) -> str:
        """Return all recorded spans formatted as newline-delimited JSON."""
        return "\n".join(json.dumps(item, ensure_ascii=False, sort_keys=True) for item in self.spans)


def _serialize_span(item: Span | dict[str, Any]) -> str:
    if isinstance(item, Span):
        return item.to_json()
    return json.dumps(item, ensure_ascii=False, sort_keys=True)


def write_spans_jsonl(
    spans: Sequence[Span | dict[str, Any]],
    path: Path,
    append: bool = False,
) -> Path:
    """Write structured spans as UTF-8 JSONL, creating parent directories if needed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(_serialize_span(item) for item in spans)
    if content:
        content += "\n"
    mode = "a" if append else "w"
    with target.open(mode, encoding="utf-8") as handle:
        handle.write(content)
    return target


def load_spans_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load structured JSONL span records from disk."""
    target = Path(path)
    spans: list[dict[str, Any]] = []
    for lineno, line in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL trace line {lineno} in {target.name}: {exc.msg}") from None
        if not isinstance(parsed, dict):
            raise ValueError(f"Each JSONL trace line must be an object (line {lineno}): {target.name}")
        spans.append(parsed)
    return spans


def _validate_duration_ms(value: Any, label: str) -> list[str]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return [f"{label}: duration_ms must be a finite non-negative number"]
    if not math.isfinite(value) or value < 0.0:
        return [f"{label}: duration_ms must be finite and >= 0 (got {value!r})"]
    return []


def _validate_span_leakage(span: dict[str, Any], label: str) -> list[str]:
    try:
        serialized = json.dumps(span, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return [f"{label}: span is not JSON-serializable"]
    issues: list[str] = []
    if _LOCAL_PATH_RE.search(serialized):
        issues.append(f"{label}: potential local filesystem path leaked in span")
    if redact_secrets(serialized) != serialized:
        issues.append(f"{label}: potential secret leaked in span")
    return issues


def validate_span_record(span: dict[str, Any], index: int = 0) -> list[str]:
    """Validate schema, finite non-negative duration, status, and redaction hygiene of one span."""
    name = span.get("name")
    label = f"span[{index}:{name}]" if isinstance(name, str) and name else f"span[{index}]"
    missing = [key for key in _REQUIRED_SPAN_KEYS if key not in span]
    if missing:
        return [f"{label}: missing required keys {missing}"]
    issues: list[str] = []
    for field_name in ("trace_id", "span_id", "name"):
        if not isinstance(span[field_name], str) or not span[field_name].strip():
            issues.append(f"{label}: '{field_name}' must be a non-empty string")
    if not isinstance(span["attrs"], dict):
        issues.append(f"{label}: 'attrs' must be a JSON object")
    if span["status"] not in VALID_SPAN_STATUSES:
        issues.append(f"{label}: invalid status '{span['status']}'")
    issues.extend(_validate_duration_ms(span["duration_ms"], label))
    issues.extend(_validate_span_leakage(span, label))
    return issues


def validate_spans(
    spans: Sequence[dict[str, Any]],
    required_stages: Sequence[str] | None = None,
) -> list[str]:
    """Validate a list of trace spans for schema hygiene, zero leaks, and stage completeness."""
    if not spans:
        return ["trace contains zero spans"]
    violations: list[str] = []
    seen_names: set[str] = set()
    for idx, span in enumerate(spans):
        violations.extend(validate_span_record(span, index=idx))
        if isinstance(span.get("name"), str):
            seen_names.add(span["name"])
    for stage in required_stages or ():
        if stage not in seen_names:
            violations.append(f"missing required stage '{stage}'")
    return list(dict.fromkeys(violations))


def resolve_required_stages(spec: str | None) -> tuple[str, ...] | None:
    """Resolve a CLI stage-set specifier ('eval', 'pipeline', or comma-separated names)."""
    if not spec:
        return None
    key = spec.strip().lower()
    if key == "eval":
        return EVAL_STAGES
    if key == "pipeline":
        return PIPELINE_STAGES
    names = tuple(part.strip() for part in spec.split(",") if part.strip())
    return names or None


def summarize_spans(spans: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate status counts and latency percentiles globally and per stage."""
    status_counts: dict[str, int] = {}
    stage_durations: dict[str, list[float]] = {}
    stage_statuses: dict[str, dict[str, int]] = {}
    all_durations: list[float] = []
    for span in spans:
        name = str(span.get("name", "unknown"))
        status = str(span.get("status", "unknown"))
        duration = float(span.get("duration_ms", 0.0))
        all_durations.append(duration)
        status_counts[status] = status_counts.get(status, 0) + 1
        stage_durations.setdefault(name, []).append(duration)
        per_stage = stage_statuses.setdefault(name, {})
        per_stage[status] = per_stage.get(status, 0) + 1
    stages = {
        name: {"status_counts": stage_statuses[name], "latency": summarize_latencies(durations)}
        for name, durations in sorted(stage_durations.items())
    }
    return {
        "total_spans": len(spans),
        "total_duration_ms": round(sum(all_durations), 4),
        "status_counts": status_counts,
        "latency": summarize_latencies(all_durations),
        "stages": stages,
    }
