"""Deterministic latency, tracing, and estimated token/cost benchmark harness."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from job_radar.grounding import audit_cited_claim, audit_resume_facts
from job_radar.llm import (
    OfflineDeterministicLLMProvider,
    generate_tailoring_selection,
)
from job_radar.retrieval import HybridRetriever, chunk_profile
from job_radar.tailor import build_tailored_html_with_citations, load_profile
from job_radar.telemetry import (
    DEFAULT_PRICING_PER_1K,
    PIPELINE_STAGES,
    Tracer,
    estimate_cost_usd,
    estimate_tokens,
    summarize_latencies,
    validate_spans,
)

EXAMPLE_PROFILE_PATH = REPO_ROOT / "examples" / "profile.example.yaml"
EXPECTED_STAGES = PIPELINE_STAGES
EXPECTED_MIN_CHUNKS = 6
EXPECTED_TOP_SOURCE_ID = "exp:acme_fintech:acme_compose_state"
SAMPLE_JOB: dict[str, Any] = {
    "id": 1,
    "company": "Acme FinTech",
    "title": "Senior Android Engineer — Payments SDK",
    "geo_bucket": "INTL_ELIGIBLE",
    "jd_raw": (
        "Build modular Kotlin Android SDKs, Jetpack Compose checkout screens, "
        "StateFlow pipelines, Room offline-first caching, and Keystore security controls."
    ),
}


def _run_iteration(profile: dict[str, Any], chunk_map: dict[str, str], tracer: Tracer) -> tuple[int, int]:
    jd = SAMPLE_JOB["jd_raw"]
    with tracer.span("retrieve", {"top_k": 6}) as attrs:
        retriever = HybridRetriever.from_profile(profile, lang="en")
        evidence = retriever.retrieve(jd, top_k=6, kind_filter="experience_bullet")
        attrs["chunks_returned"] = len(evidence)
        attrs["top_source_id"] = evidence[0].source_id if evidence else ""

    prompt = f"Job: {SAMPLE_JOB['title']}\nJD: {jd}\nEvidence:\n" + "\n".join(
        f"- [{item.source_id}] {item.text}" for item in evidence
    )
    allowed_source_ids = [item.source_id for item in evidence]
    with tracer.span("llm_select", {"provider": "offline-deterministic", "allow_list_enforced": True}) as attrs:
        provider = OfflineDeterministicLLMProvider(evidence=evidence, angle="fintech_payments")
        response = generate_tailoring_selection(
            provider,
            prompt,
            allowed_source_ids=allowed_source_ids,
            max_retries=1,
        )
        attrs["attempts"] = response.attempts
        attrs["selected_count"] = len(response.parsed["selected_source_ids"])
        attrs["allow_list_size"] = len(allowed_source_ids)

    with tracer.span("grounding_audit") as attrs:
        pack = build_tailored_html_with_citations(SAMPLE_JOB, profile, retriever=retriever)
        html_doc = pack["html"]
        findings = audit_resume_facts(html_doc, profile)
        for bullet in pack["selected_bullets"]:
            findings.extend(audit_cited_claim(bullet["text"], bullet["citations"], chunk_map, profile))
        attrs["findings_count"] = len(findings)
        if findings:
            raise ValueError(f"Benchmark grounding failed: {findings}")

    with tracer.span("pdf_render") as attrs:
        attrs["_status"] = "skipped"
        attrs["reason"] = "offline_dry_run_no_browser"
        attrs["html_bytes"] = len(html_doc.encode("utf-8"))

    return estimate_tokens(prompt), estimate_tokens(response.raw_text)


def _format_markdown(
    iterations: int,
    stage_stats: dict[str, dict[str, float]],
    e2e_stats: dict[str, float],
    in_tokens: int,
    out_tokens: int,
) -> str:
    lines = [
        "# Deterministic Pipeline Benchmark Sample",
        "",
        "- **Profile:** `examples/profile.example.yaml` (fictional persona `Alex Rivera`)",
        f"- **Iterations:** {iterations} (cold retriever build per iteration, 100% offline)",
        "- **LLM Select Stage:** runs `generate_tailoring_selection()` with `source_id` allow-list enforcement against `OfflineDeterministicLLMProvider` (offline, zero live API calls)",
        "- **PDF Render Stage:** skipped in offline harness (`status=skipped`, no headless browser invoked)",
        "",
        "## Latency Summary (ms)",
        "",
        "| Stage | Count | p50 (ms) | p95 (ms) | Max (ms) | Mean (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for stage, stats in (*stage_stats.items(), ("end_to_end", e2e_stats)):
        lines.append(
            f"| `{stage}` | {int(stats['count'])} | {stats['p50_ms']:.3f} | "
            f"{stats['p95_ms']:.3f} | {stats['max_ms']:.3f} | {stats['mean_ms']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Estimated Token & Cost Comparison (per run)",
            "",
            f"- **Estimated Input Tokens:** ~{in_tokens} (heuristic: `ceil(chars / 4)`)",
            f"- **Estimated Output Tokens:** ~{out_tokens} (heuristic: `ceil(chars / 4)`)",
            "",
            "| Provider Key | Input ($/1K) | Output ($/1K) | Est. Cost / Run (USD) | Mode |",
            "| :--- | ---: | ---: | ---: | :--- |",
        ]
    )
    for key, (in_rate, out_rate) in DEFAULT_PRICING_PER_1K.items():
        cost = estimate_cost_usd(key, in_tokens, out_tokens)
        mode = "Active offline default" if key == "offline-deterministic" else "Configurable reference estimate"
        lines.append(f"| `{key}` | ${in_rate:.5f} | ${out_rate:.5f} | ${cost:.8f} | {mode} |")
    lines.append("")
    return "\n".join(lines)


def _check_single_span(span: dict[str, Any]) -> list[str]:
    name = str(span.get("name", ""))
    status = str(span.get("status", ""))
    attrs = span.get("attrs") or {}
    issues: list[str] = []
    if status == "error":
        issues.append(f"stage '{name}' ended with error status")
    if name == "retrieve":
        if int(attrs.get("chunks_returned", 0)) < EXPECTED_MIN_CHUNKS:
            issues.append(f"retrieve chunks_returned < {EXPECTED_MIN_CHUNKS}")
        if attrs.get("top_source_id") != EXPECTED_TOP_SOURCE_ID:
            issues.append(f"retrieve top_source_id '{attrs.get('top_source_id')}' != '{EXPECTED_TOP_SOURCE_ID}'")
    elif name == "llm_select":
        if int(attrs.get("attempts", 0)) != 1 or int(attrs.get("selected_count", 0)) < 1:
            issues.append("llm_select must succeed in 1 attempt with >= 1 selected chunk")
        if attrs.get("allow_list_enforced") is not True:
            issues.append("llm_select must enforce the retrieved source_id allow-list")
        if int(attrs.get("allow_list_size", 0)) < int(attrs.get("selected_count", 0)):
            issues.append("llm_select allow_list_size must be >= selected_count")
    elif name == "grounding_audit" and int(attrs.get("findings_count", 0)) != 0:
        issues.append(f"grounding_audit reported {attrs.get('findings_count')} findings")
    elif name == "pdf_render" and (status != "skipped" or int(attrs.get("html_bytes", 0)) <= 0):
        issues.append("pdf_render must be status='skipped' with html_bytes > 0 in offline mode")
    return issues


def check_benchmark_gates(
    all_spans: list[dict[str, Any]],
    iterations: int,
    in_tokens: int,
    out_tokens: int,
) -> list[str]:
    """Validate deterministic retrieval, grounding, cost, and span-completeness invariants."""
    violations = validate_spans(all_spans, required_stages=EXPECTED_STAGES)
    if len(all_spans) != iterations * len(EXPECTED_STAGES):
        violations.append(f"expected {iterations * len(EXPECTED_STAGES)} spans, got {len(all_spans)}")
    counts = {stage: sum(1 for sp in all_spans if sp.get("name") == stage) for stage in EXPECTED_STAGES}
    for stage, count in counts.items():
        if count != iterations:
            violations.append(f"stage '{stage}' ran {count} times, expected {iterations}")
    for span in all_spans:
        violations.extend(_check_single_span(span))
    if in_tokens <= 0 or out_tokens <= 0:
        violations.append("token estimates must be > 0")
    if estimate_cost_usd("offline-deterministic", in_tokens, out_tokens) != 0.0:
        violations.append("offline-deterministic estimated cost must equal $0.0")
    return list(dict.fromkeys(violations))


def run_benchmark(
    iterations: int,
    traces_out: Path | None = None,
    check: bool = False,
) -> tuple[str, list[dict[str, Any]], list[str]]:
    """Execute deterministic traced iterations and return report, spans, and gate violations."""
    profile = load_profile(EXAMPLE_PROFILE_PATH)
    chunk_map = {chunk.source_id: chunk.text for chunk in chunk_profile(profile, lang="en")}
    stage_times: dict[str, list[float]] = {stage: [] for stage in EXPECTED_STAGES}
    e2e_times: list[float] = []
    in_tokens = out_tokens = 0
    all_spans: list[dict[str, Any]] = []
    if traces_out is not None and traces_out.exists():
        traces_out.unlink()

    for _ in range(iterations):
        tracer = Tracer(jsonl_path=traces_out)
        in_tokens, out_tokens = _run_iteration(profile, chunk_map, tracer)
        all_spans.extend(tracer.spans)
        total_ms = 0.0
        for sp in tracer.spans:
            if sp["name"] in stage_times:
                stage_times[sp["name"]].append(float(sp["duration_ms"]))
            total_ms += float(sp["duration_ms"])
        e2e_times.append(total_ms)

    stage_stats = {name: summarize_latencies(vals) for name, vals in stage_times.items()}
    e2e_stats = summarize_latencies(e2e_times)
    report = _format_markdown(iterations, stage_stats, e2e_stats, in_tokens, out_tokens)
    violations = check_benchmark_gates(all_spans, iterations, in_tokens, out_tokens) if check else []
    if check:
        status = "PASS" if not violations else "FAIL"
        report += f"\nDeterministic Benchmark Gate: {status}\n"
        for item in violations:
            report += f"- FAIL: {item}\n"
    return report, all_spans, violations


def main() -> int:
    """CLI entrypoint for the deterministic latency/cost benchmark harness."""
    parser = argparse.ArgumentParser(description="Benchmark offline RAG + LLM + grounding pipeline")
    parser.add_argument("--iterations", type=int, default=30, help="Number of deterministic iterations")
    parser.add_argument("--out", default=None, help="Optional markdown report output path")
    parser.add_argument("--traces-out", default=None, help="Optional JSONL trace output path")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Enforce deterministic quality invariants (no wall-clock assertions)",
    )
    args = parser.parse_args()

    traces_path = Path(args.traces_out) if args.traces_out else None
    report, _, violations = run_benchmark(max(1, args.iterations), traces_out=traces_path, check=args.check)
    print(report, end="")
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
