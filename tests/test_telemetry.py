"""Unit tests for structured JSON tracing, latency stats, and token/cost estimation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from job_radar.telemetry import (
    EVAL_STAGES,
    PIPELINE_STAGES,
    Span,
    Tracer,
    estimate_cost_usd,
    estimate_tokens,
    load_spans_jsonl,
    percentile,
    resolve_required_stages,
    summarize_latencies,
    summarize_spans,
    validate_spans,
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


def test_validate_spans_missing_stage_fail_closed_and_empty() -> None:
    """validate_spans fails closed on empty traces and any missing required stage."""
    assert validate_spans([]) == ["trace contains zero spans"]
    partial = [Span("t-1", f"s-{i}", name, 1.0, "ok").to_dict() for i, name in enumerate(PIPELINE_STAGES[:-1])]
    violations = validate_spans(partial, required_stages=PIPELINE_STAGES)
    assert violations == ["missing required stage 'pdf_render'"]

    complete = [*partial, Span("t-1", "s-9", "pdf_render", 0.0, "skipped").to_dict()]
    assert validate_spans(complete, required_stages=PIPELINE_STAGES) == []
    assert resolve_required_stages("eval") == EVAL_STAGES
    assert resolve_required_stages("pipeline") == PIPELINE_STAGES
    assert resolve_required_stages("a, b") == ("a", "b")
    assert resolve_required_stages(None) is None


@pytest.mark.parametrize("bad_duration", [-0.1, float("nan"), float("inf"), float("-inf"), True, "1.0"])
def test_validate_spans_rejects_invalid_duration_and_status(bad_duration: Any) -> None:
    """validate_spans rejects negative, NaN, infinite, boolean, and non-numeric durations and bad statuses."""
    span = {
        "trace_id": "t-1",
        "span_id": "s-1",
        "name": "retrieve",
        "duration_ms": bad_duration,
        "status": "bogus",
        "attrs": {},
    }
    violations = validate_spans([span])
    assert any("duration_ms" in item for item in violations)
    assert any("invalid status 'bogus'" in item for item in violations)


def test_validate_spans_rejects_secret_and_local_path_leakage() -> None:
    """validate_spans blocks secrets and local Windows/POSIX paths without flagging https URLs."""
    clean = Span("t-1", "s-1", "retrieve", 1.2, "ok", {"ref": "https://example.com/ok"}).to_dict()
    assert validate_spans([clean]) == []

    secret_span = Span("t-1", "s-2", "llm_select", 1.0, "ok", {"err": "api_key=sk-demo-secret"}).to_dict()
    assert any("secret" in item for item in validate_spans([secret_span]))

    win_span = Span("t-1", "s-3", "retrieve", 1.0, "ok", {"path": r"C:\Users\alice\data.yaml"}).to_dict()
    posix_span = Span("t-1", "s-4", "retrieve", 1.0, "ok", {"path": "/home/alice/data.yaml"}).to_dict()
    assert any("path" in item for item in validate_spans([win_span]))
    assert any("path" in item for item in validate_spans([posix_span]))


def test_load_spans_jsonl_invalid_lines_and_cli_trace_check(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Invalid JSONL lines, NaN durations, and missing stages fail closed via load_spans_jsonl and cmd_trace --check."""
    from job_radar.radar_vagas import cmd_trace

    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text('{"name":"ok"}\n{not-json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSONL trace line 2"):
        load_spans_jsonl(bad_json)
    assert cmd_trace(str(bad_json), check=True) == 1
    assert "Invalid JSONL trace line 2" in capsys.readouterr().err

    non_obj = tmp_path / "array.jsonl"
    non_obj.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be an object"):
        load_spans_jsonl(non_obj)

    nan_trace = tmp_path / "nan.jsonl"
    nan_trace.write_text(
        '{"trace_id":"t","span_id":"s","name":"fact_audit","duration_ms":NaN,"status":"ok","attrs":{}}\n',
        encoding="utf-8",
    )
    assert cmd_trace(str(nan_trace), check=True, require_stages="eval") == 1
    err = capsys.readouterr().err
    assert "duration_ms" in err and "missing required stage 'geo_classification'" in err

    valid_eval = tmp_path / "valid_eval.jsonl"
    write_spans_jsonl([Span("t", f"s-{i}", st, 1.5, "ok") for i, st in enumerate(EVAL_STAGES)], valid_eval)
    assert cmd_trace(str(valid_eval), check=True, require_stages="eval") == 0
