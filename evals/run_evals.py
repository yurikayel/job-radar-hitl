"""Deterministic AI evaluation suite with CI regression gates for grounding, geo, and RAG retrieval."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from job_radar.filters import (
    KEYWORD_OVERLAP_MAX_PCT,
    KEYWORD_OVERLAP_MIN_PCT,
    classify_geo_eligibility,
    detect_contract_and_modality,
    is_overlap_in_target_window,
    score_job_deterministic,
)
from job_radar.grounding import audit_cited_claim, audit_company_attribution, audit_resume_facts
from job_radar.retrieval import HybridRetriever, chunk_profile
from job_radar.tailor import load_profile
from job_radar.telemetry import Tracer, write_spans_jsonl

EXAMPLE_PROFILE_PATH = REPO_ROOT / "examples" / "profile.example.yaml"
CASES_PATH = REPO_ROOT / "evals" / "cases.json"
MIN_FACT_CASES = 104
MIN_F1 = 0.90
MAX_FPR = 0.10


def _load_cases(cases_path: Path = CASES_PATH) -> tuple[dict[str, Any], str, str]:
    raw_text = cases_path.read_text(encoding="utf-8")
    canonical = raw_text.replace("\r\n", "\n").encode("utf-8")
    sha256 = hashlib.sha256(canonical).hexdigest()
    data = json.loads(raw_text)
    version = str(data.get("dataset_version", "unknown"))
    return data, version, sha256


def _make_todo_profile(base: dict[str, Any]) -> dict[str, Any]:
    cloned = copy.deepcopy(base)
    cloned["metrics_todo"] = ["Draft unverified metric: 42% cold start drop across 75K+ beta sessions."]
    return cloned


def _build_chunk_map(profile: dict[str, Any]) -> dict[str, str]:
    merged: dict[str, str] = {}
    for lang in ("en", "pt"):
        for chunk in chunk_profile(profile, lang=lang):
            merged[chunk.source_id] = (
                f"{merged[chunk.source_id]} {chunk.text}" if chunk.source_id in merged else chunk.text
            )
    return merged


def _evaluate_fact_case(
    case: dict[str, Any],
    base_profile: dict[str, Any],
    todo_profile: dict[str, Any],
    chunk_map: dict[str, str],
) -> list[str]:
    active = todo_profile if case.get("use_todo_profile") else base_profile
    findings = audit_resume_facts(case["text"], active)
    if case.get("company"):
        findings.extend(audit_company_attribution([{"company": case["company"], "text": case["text"]}], active))
    if case.get("citations"):
        findings.extend(audit_cited_claim(case["text"], case["citations"], chunk_map, active))
    return findings


def eval_fact_audit(cases: list[dict[str, Any]], profile: dict[str, Any]) -> dict[str, Any]:
    """Compute TP, FP, TN, FN, Precision, Recall, F1, FPR, and critical adversarial escapes."""
    todo_profile = _make_todo_profile(profile)
    chunk_map = _build_chunk_map(profile)
    tp = fp = tn = fn = 0
    critical_escapes: list[str] = []
    false_positives: list[str] = []
    for case in cases:
        flagged = bool(_evaluate_fact_case(case, profile, todo_profile, chunk_map))
        expected = bool(case["should_flag"])
        if expected and flagged:
            tp += 1
        elif expected and not flagged:
            fn += 1
            if case.get("critical"):
                critical_escapes.append(case["id"])
        elif not expected and flagged:
            fp += 1
            false_positives.append(case["id"])
        else:
            tn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "total": len(cases),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "critical_escapes": critical_escapes,
        "false_positives": false_positives,
    }


def eval_geo_classification(cases: list[dict[str, Any]]) -> tuple[float, int, int]:
    """Measure exact-match accuracy on labeled geo/US-only hard-blocker cases."""
    ok = sum(
        int(classify_geo_eligibility(c["location"], c["description"], c["is_remote"], c["title"]) == c["expected"])
        for c in cases
    )
    return ok / len(cases), ok, len(cases)


def eval_overlap_window(cases: list[dict[str, Any]]) -> tuple[float, int, int]:
    """Measure compliance of keyword overlap target-window helper (40%-59%)."""
    ok = 0
    for c in cases:
        _, overlap = score_job_deterministic(c["title"], c["jd"], c["geo"], [])
        ok += int(
            is_overlap_in_target_window(overlap, KEYWORD_OVERLAP_MIN_PCT, KEYWORD_OVERLAP_MAX_PCT) == c["expected"]
        )
    return ok / len(cases), ok, len(cases)


def eval_hybrid_retrieval(cases: list[dict[str, Any]], profile: dict[str, Any]) -> tuple[float, int, int]:
    """Measure Recall@3 of HybridRetriever (BM25 + local TF-IDF cosine + RRF)."""
    retriever = HybridRetriever.from_profile(profile, lang="en")
    hits = 0
    for case in cases:
        results = retriever.retrieve(case["query"], top_k=3, kind_filter="experience_bullet")
        hits += int(case["expected_source_id"] in {item.source_id for item in results})
    return hits / len(cases), hits, len(cases)


def eval_contract_detection(cases: list[dict[str, Any]]) -> tuple[float, int, int]:
    """Measure exact-match accuracy of PT<->EN contract, work modality, and overlap detector."""
    if not cases:
        return 1.0, 0, 0
    ok = 0
    for case in cases:
        detected = detect_contract_and_modality(case["title"], case["description"], case.get("location", ""))
        matched = (
            list(detected.contract_models) == case["expected_contracts"]
            and list(detected.work_modes) == case["expected_modes"]
            and list(detected.overlap_signals) == case["expected_overlaps"]
        )
        ok += int(matched)
    return ok / len(cases), ok, len(cases)


def _format_report(
    fact: dict[str, Any],
    geo: tuple[float, int, int],
    ov: tuple[float, int, int],
    ret: tuple[float, int, int],
    contract: tuple[float, int, int] = (1.0, 0, 0),
    dataset_version: str = "unknown",
    dataset_sha256: str = "",
) -> tuple[str, bool]:
    rows = [
        (
            "Fact Audit Cases",
            f"{fact['total']} (TP={fact['tp']}, FP={fact['fp']}, TN={fact['tn']}, FN={fact['fn']})",
            f">= {MIN_FACT_CASES}",
            "PASS" if fact["total"] >= MIN_FACT_CASES else "FAIL",
        ),
        (
            "Fact Audit Precision",
            f"{fact['precision'] * 100:.1f}%",
            ">= 90.0%",
            "PASS" if fact["precision"] >= 0.90 else "FAIL",
        ),
        ("Fact Audit Recall", f"{fact['recall'] * 100:.1f}%", ">= 90.0%", "PASS" if fact["recall"] >= 0.90 else "FAIL"),
        ("Fact Audit F1", f"{fact['f1']:.4f}", f">= {MIN_F1:.2f}", "PASS" if fact["f1"] >= MIN_F1 else "FAIL"),
        (
            "False Positive Rate (FPR)",
            f"{fact['fpr'] * 100:.1f}%",
            f"<= {MAX_FPR * 100:.1f}%",
            "PASS" if fact["fpr"] <= MAX_FPR else "FAIL",
        ),
        (
            "Critical Adversarial Escapes",
            f"{len(fact['critical_escapes'])}",
            "0",
            "PASS" if not fact["critical_escapes"] else "FAIL",
        ),
        (
            "Geo/US-Only Accuracy",
            f"{geo[0] * 100:.1f}% ({geo[1]}/{geo[2]})",
            "100.0%",
            "PASS" if geo[0] == 1.0 else "FAIL",
        ),
        (
            "Overlap Window (40-59%)",
            f"{ov[0] * 100:.1f}% ({ov[1]}/{ov[2]})",
            "100.0%",
            "PASS" if ov[0] == 1.0 else "FAIL",
        ),
        (
            "Hybrid Retrieval Recall@3",
            f"{ret[0] * 100:.1f}% ({ret[1]}/{ret[2]})",
            "100.0%",
            "PASS" if ret[0] == 1.0 else "FAIL",
        ),
    ]
    if contract[2] > 0:
        rows.append(
            (
                "Contract/Modality Accuracy",
                f"{contract[0] * 100:.1f}% ({contract[1]}/{contract[2]})",
                "100.0%",
                "PASS" if contract[0] == 1.0 else "FAIL",
            )
        )
    lines = [
        "# Deterministic Evaluation Report",
        "",
        f"- **Dataset Version:** `{dataset_version}`",
        f"- **Dataset SHA-256:** `{dataset_sha256}`",
        "",
        "| Metric | Result | Target | Status |",
        "| :--- | :--- | :--- | :--- |",
        *[f"| {name} | {result} | {target} | {status} |" for name, result, target, status in rows],
    ]
    if fact["critical_escapes"]:
        lines.append(f"\nCritical escapes: {', '.join(fact['critical_escapes'])}")
    if fact["false_positives"]:
        lines.append(f"\nFalse positives: {', '.join(fact['false_positives'])}")
    passed = all(status == "PASS" for _, _, _, status in rows)
    return "\n".join(lines) + "\n", passed


def _build_json_payload(
    fact: dict[str, Any],
    metrics: dict[str, tuple[float, int, int]],
    dataset_version: str,
    dataset_sha256: str,
    passed: bool,
) -> dict[str, Any]:
    geo, ov, ret, contract = metrics["geo"], metrics["overlap"], metrics["retrieval"], metrics["contract"]
    return {
        "dataset_version": dataset_version,
        "dataset_sha256": dataset_sha256,
        "passed": passed,
        "fact_audit": fact,
        "geo": {"accuracy": geo[0], "passed": geo[1], "total": geo[2]},
        "overlap": {"accuracy": ov[0], "passed": ov[1], "total": ov[2]},
        "retrieval": {"recall_at_3": ret[0], "hits": ret[1], "total": ret[2]},
        "contract_modality": {"accuracy": contract[0], "passed": contract[1], "total": contract[2]},
    }


def _run_traced_suite(
    data: dict[str, Any],
    profile: dict[str, Any],
    tracer: Tracer,
) -> tuple[dict[str, Any], dict[str, tuple[float, int, int]]]:
    with tracer.span("fact_audit", {"cases": len(data["fact_audit_cases"])}) as attrs:
        fact = eval_fact_audit(data["fact_audit_cases"], profile)
        attrs["f1"] = round(fact["f1"], 4)
        attrs["critical_escapes"] = len(fact["critical_escapes"])
    with tracer.span("geo_classification", {"cases": len(data["geo_cases"])}) as attrs:
        geo = eval_geo_classification(data["geo_cases"])
        attrs["accuracy"] = round(geo[0], 4)
    with tracer.span("overlap_window", {"cases": len(data["overlap_cases"])}) as attrs:
        ov = eval_overlap_window(data["overlap_cases"])
        attrs["accuracy"] = round(ov[0], 4)
    with tracer.span("hybrid_retrieval", {"cases": len(data["retrieval_cases"])}) as attrs:
        ret = eval_hybrid_retrieval(data["retrieval_cases"], profile)
        attrs["recall_at_3"] = round(ret[0], 4)
    contract_cases = data.get("contract_cases", [])
    with tracer.span("contract_detection", {"cases": len(contract_cases)}) as attrs:
        contract = eval_contract_detection(contract_cases)
        attrs["accuracy"] = round(contract[0], 4)
    return fact, {"geo": geo, "overlap": ov, "retrieval": ret, "contract": contract}


def main() -> int:
    """Run all deterministic evaluations and exit non-zero on regression."""
    parser = argparse.ArgumentParser(description="Run deterministic job-radar-hitl evaluations")
    parser.add_argument("--markdown-out", default=None, help="Optional path to write markdown report")
    parser.add_argument("--json-out", default=None, help="Optional path to write JSON report")
    parser.add_argument("--cases", default=None, help="Optional path to evaluation cases JSON")
    parser.add_argument("--trace-out", default=None, help="Optional path to export JSONL trace spans")
    args = parser.parse_args()

    cases_path = Path(args.cases) if args.cases else CASES_PATH
    data, dataset_version, dataset_sha256 = _load_cases(cases_path)
    profile = load_profile(EXAMPLE_PROFILE_PATH)
    tracer = Tracer()
    fact, metrics = _run_traced_suite(data, profile, tracer)
    report, passed = _format_report(
        fact,
        metrics["geo"],
        metrics["overlap"],
        metrics["retrieval"],
        metrics["contract"],
        dataset_version,
        dataset_sha256,
    )
    print(report, end="")
    if args.markdown_out:
        out_path = Path(args.markdown_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = _build_json_payload(fact, metrics, dataset_version, dataset_sha256, passed)
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.trace_out:
        write_spans_jsonl(tracer.spans, Path(args.trace_out))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
