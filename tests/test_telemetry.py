"""Unit tests for structured JSON tracing, latency stats, and token/cost estimation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from job_radar.telemetry import (
    PIPELINE_STAGES,
    Span,
    Tracer,
    estimate_cost_usd,
    estimate_tokens,
    load_spans_jsonl,
    percentile,
    summarize_latencies,
    summarize_spans,
    write_spans_jsonl,
)


def test_tracer_records_pipeline_stages_to_list_sink_and_jsonl(tmp_path: Path) -> None:
    """Tracer emits valid JSON spans with required keys to memory, callback, and JSONL."""
    captured: list[dict[str, Any]] = []
    jsonl_file = tmp_path / "traces" / "run.jsonl"
    tracer = Tracer(trace_id="trace-test-001", sink=captured.append, jsonl_path=jsonl_file)

    for stage in PIPELINE_STAGES:
        with tracer.span(stage, {"stage_hint": stage}) as attrs:
            attrs["ok_flag"] = True

    assert len(tracer.spans) == 4
    assert len(captured) == 4
    lines = [json.loads(line) for line in jsonl_file.read_text(encoding="utf-8").splitlines()]
    assert [row["name"] for row in lines] == list(PIPELINE_STAGES)
    for row in lines:
        assert {"trace_id", "span_id", "name", "duration_ms", "status", "attrs"} <= set(row.keys())
        assert row["trace_id"] == "trace-test-001"
        assert row["status"] == "ok"
        assert row["duration_ms"] >= 0.0
    assert len(tracer.to_jsonl().splitlines()) == 4


def test_tracer_marks_error_and_skipped_status() -> None:
    """Tracer records error status on raised exceptions and honors explicit _status override."""
    tracer = Tracer(trace_id="trace-err-001")
    with pytest.raises(RuntimeError, match="boom"), tracer.span("llm_select"):
        raise RuntimeError("boom")
    with tracer.span("pdf_render") as attrs:
        attrs["_status"] = "skipped"
        attrs["reason"] = "no_browser"

    assert tracer.spans[0]["status"] == "error"
    assert tracer.spans[0]["attrs"]["error_type"] == "RuntimeError"
    assert tracer.spans[1]["status"] == "skipped"
    assert tracer.spans[1]["attrs"]["reason"] == "no_browser"


def test_latency_percentiles_and_summary() -> None:
    """Percentile and summarize_latencies compute exact deterministic aggregates."""
    assert percentile([], 95.0) == 0.0
    assert percentile([7.5], 50.0) == 7.5
    stats = summarize_latencies([1.0, 2.0, 3.0, 4.0, 5.0])
    assert stats["count"] == 5.0
    assert stats["min_ms"] == 1.0
    assert stats["p50_ms"] == 3.0
    assert stats["p95_ms"] == 4.8
    assert stats["max_ms"] == 5.0
    assert stats["mean_ms"] == 3.0
    assert summarize_latencies([])["count"] == 0.0


def test_token_and_cost_estimation() -> None:
    """Offline default costs $0.0 while API estimates scale deterministically with token count."""
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcdefghij") == 3
    assert estimate_cost_usd("offline-deterministic", 1000, 500) == 0.0
    custom = {"custom-api": (0.002, 0.004)}
    assert estimate_cost_usd("custom-api", 500, 250, pricing_table=custom) == 0.002
    with pytest.raises(KeyError, match="missing-provider"):
        estimate_cost_usd("missing-provider", 100, 100)


def test_write_load_and_summarize_spans_jsonl(tmp_path: Path) -> None:
    """write_spans_jsonl persists Span and dict records; summarize_spans aggregates status and latency."""
    out_file = tmp_path / "nested" / "trace.jsonl"
    first = Span("t-1", "s-1", "retrieve", 10.0, "ok", {"k": 1})
    second = {"trace_id": "t-1", "span_id": "s-2", "name": "retrieve", "duration_ms": 20.0, "status": "ok"}
    third = Span("t-1", "s-3", "pdf_render", 5.0, "skipped", {"reason": "offline"})

    write_spans_jsonl([first, second], out_file)
    write_spans_jsonl([third], out_file, append=True)
    loaded = load_spans_jsonl(out_file)
    assert len(loaded) == 3

    summary = summarize_spans(loaded)
    assert summary["total_spans"] == 3
    assert summary["total_duration_ms"] == 35.0
    assert summary["status_counts"] == {"ok": 2, "skipped": 1}
    assert summary["stages"]["retrieve"]["latency"]["p50_ms"] == 15.0
    assert summary["stages"]["pdf_render"]["status_counts"] == {"skipped": 1}


def test_cli_trace_summarizes_jsonl_file(tmp_path: Path) -> None:
    """job-radar trace summarizes an exported JSONL trace and optionally writes JSON output."""
    from job_radar.radar_vagas import cmd_trace

    trace_path = tmp_path / "eval_trace.jsonl"
    summary_path = tmp_path / "summary.json"
    write_spans_jsonl([Span("t-cli", "s-1", "fact_audit", 12.5, "ok")], trace_path)
    assert cmd_trace(str(trace_path), json_out=str(summary_path)) == 0
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["total_spans"] == 1
    assert payload["stages"]["fact_audit"]["latency"]["max_ms"] == 12.5
