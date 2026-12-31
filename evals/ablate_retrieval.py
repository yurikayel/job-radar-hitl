"""Offline deterministic retrieval ablation harness (BM25 vs Dense vs Hybrid RRF)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from job_radar.retrieval import RRF_K, HybridRetriever, tokenize
from job_radar.tailor import load_profile

EXAMPLE_PROFILE_PATH = REPO_ROOT / "examples" / "profile.example.yaml"
CASES_PATH = REPO_ROOT / "evals" / "cases.json"
DEFAULT_MIN_RECALL_AT_3 = 1.0
DEFAULT_MIN_MRR = 0.90

MODES: tuple[tuple[str, str], ...] = (
    ("bm25", "BM25-only (lexical)"),
    ("dense", "Dense/Vector-only (Local TF-IDF)"),
    ("hybrid", "Hybrid RRF (`BM25 + Dense`)"),
)

PT_QUERY_MARKERS = frozenset(
    {
        "arquitetura",
        "banco",
        "carteira",
        "carteiras",
        "concorrencia",
        "dados",
        "modulo",
        "modulos",
        "pagamento",
        "pagamentos",
        "seguranca",
        "sincronizacao",
        "tela",
        "telas",
        "teste",
        "testes",
    }
)


def _load_dataset(cases_path: Path) -> tuple[list[dict[str, Any]], str, str]:
    raw_text = cases_path.read_text(encoding="utf-8")
    sha256 = hashlib.sha256(raw_text.replace("\r\n", "\n").encode("utf-8")).hexdigest()
    data = json.loads(raw_text)
    version = str(data.get("dataset_version", "unknown"))
    return list(data.get("retrieval_cases", [])), version, sha256


def classify_query_language(query: str) -> str:
    """Classify a retrieval query as cross-lingual PT->EN or monolingual EN->EN."""
    return "pt_en" if any(tok in PT_QUERY_MARKERS for tok in tokenize(query)) else "en_en"


def compute_rank_metrics(ranks: list[int]) -> dict[str, float]:
    """Compute exact Recall@1, Recall@3, MRR, and NDCG@3 from 1-indexed ranks (0 = miss)."""
    total = len(ranks)
    if total == 0:
        return {"count": 0.0, "recall_at_1": 0.0, "recall_at_3": 0.0, "mrr": 0.0, "ndcg_at_3": 0.0}
    r1 = sum(1 for r in ranks if r == 1) / total
    r3 = sum(1 for r in ranks if 1 <= r <= 3) / total
    mrr = sum((1.0 / r) for r in ranks if r >= 1) / total
    ndcg3 = sum((1.0 / math.log2(r + 1)) for r in ranks if 1 <= r <= 3) / total
    return {
        "count": float(total),
        "recall_at_1": r1,
        "recall_at_3": r3,
        "mrr": mrr,
        "ndcg_at_3": ndcg3,
    }


def _rank_for_case(retriever: HybridRetriever, case: dict[str, Any], mode: str, kind_filter: str | None) -> int:
    results = retriever.retrieve(
        case["query"],
        top_k=len(retriever.chunks),
        kind_filter=kind_filter,
        mode=mode,
    )
    expected = case["expected_source_id"]
    for pos, item in enumerate(results, 1):
        if item.source_id == expected:
            return pos
    return 0


def evaluate_scope(
    retriever: HybridRetriever,
    cases: list[dict[str, Any]],
    kind_filter: str | None,
) -> dict[str, dict[str, dict[str, float]]]:
    """Evaluate all three retrieval modes across overall, EN->EN, and PT->EN slices."""
    splits: dict[str, list[dict[str, Any]]] = {
        "overall": cases,
        "en_en": [c for c in cases if classify_query_language(c["query"]) == "en_en"],
        "pt_en": [c for c in cases if classify_query_language(c["query"]) == "pt_en"],
    }
    output: dict[str, dict[str, dict[str, float]]] = {}
    for split_name, subset in splits.items():
        mode_metrics: dict[str, dict[str, float]] = {}
        for mode_key, _ in MODES:
            ranks = [_rank_for_case(retriever, case, mode_key, kind_filter) for case in subset]
            mode_metrics[mode_key] = compute_rank_metrics(ranks)
        output[split_name] = mode_metrics
    return output


def check_ablation_gates(
    unfiltered: dict[str, dict[str, dict[str, float]]],
    filtered: dict[str, dict[str, dict[str, float]]],
    min_recall_at_3: float = DEFAULT_MIN_RECALL_AT_3,
    min_mrr: float = DEFAULT_MIN_MRR,
) -> list[str]:
    """Assert Hybrid RRF meets quality floors and never regresses below single-mode baselines."""
    violations: list[str] = []
    for scope_name, scope in (("unfiltered", unfiltered), ("experience_bullet", filtered)):
        overall = scope["overall"]
        hybrid, bm25, dense = overall["hybrid"], overall["bm25"], overall["dense"]
        if hybrid["recall_at_3"] < min_recall_at_3:
            violations.append(
                f"{scope_name}: Hybrid Recall@3 {hybrid['recall_at_3']:.4f} < floor {min_recall_at_3:.4f}"
            )
        if hybrid["mrr"] < min_mrr:
            violations.append(f"{scope_name}: Hybrid MRR {hybrid['mrr']:.4f} < floor {min_mrr:.4f}")
        for metric in ("recall_at_3", "mrr", "ndcg_at_3"):
            baseline_best = max(bm25[metric], dense[metric])
            if hybrid[metric] + 1e-12 < baseline_best:
                violations.append(
                    f"{scope_name}: Hybrid {metric} {hybrid[metric]:.4f} regressed below baseline {baseline_best:.4f}"
                )
    return violations


def _format_table(title: str, scope: dict[str, dict[str, dict[str, float]]]) -> list[str]:
    lines = [
        f"## {title}",
        "",
        "| Mode | Slice | n | Recall@1 | Recall@3 | MRR | NDCG@3 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode_key, label in MODES:
        for split_key, split_label in (("overall", "Overall"), ("en_en", "EN→EN"), ("pt_en", "PT→EN")):
            m = scope[split_key][mode_key]
            n = int(m["count"])
            lines.append(
                f"| {label} | {split_label} | {n} | {m['recall_at_1']:.4f} | "
                f"{m['recall_at_3']:.4f} | {m['mrr']:.4f} | {m['ndcg_at_3']:.4f} |"
            )
    lines.append("")
    return lines


def _format_report(
    unfiltered: dict[str, dict[str, dict[str, float]]],
    filtered: dict[str, dict[str, dict[str, float]]],
    meta: tuple[str, str, int, int],
    violations: list[str] | None = None,
) -> str:
    version, sha256, total_chunks, bullet_chunks = meta
    n_all = int(unfiltered["overall"]["hybrid"]["count"])
    n_en = int(unfiltered["en_en"]["hybrid"]["count"])
    n_pt = int(unfiltered["pt_en"]["hybrid"]["count"])
    u_hyb, u_den = unfiltered["overall"]["hybrid"], unfiltered["overall"]["dense"]
    f_hyb = filtered["overall"]["hybrid"]
    lines = [
        "# Retrieval Ablation Matrix (Offline Deterministic)",
        "",
        f"- **Dataset:** `evals/cases.json` v`{version}` (`{sha256[:12]}…`) — **{n_all} queries** ({n_en} EN→EN, {n_pt} PT→EN cross-lingual)",
        f"- **Profile:** `examples/profile.example.yaml` (fictional persona `Alex Rivera`, {total_chunks} total chunks / {bullet_chunks} `experience_bullet` chunks)",
        f"- **Ranking Engine:** Real `HybridRetriever.retrieve(mode=...)` in `src/job_radar/retrieval.py` (`RRF_K = {RRF_K}`, shared `expand_cross_lingual_query()`)",
        "",
        "> **Offline Embedder Disclaimer:** Dense/Vector-only mode runs with `LocalTfidfEmbeddingProvider` "
        "(deterministic L2-normalized local TF-IDF vectors computed offline in Python). It does **not** call "
        "a live neural embedding API (such as Gemini or OpenAI embeddings). Production API adapters remain "
        "optional and opt-in.",
        "",
        *_format_table(f"Unfiltered Corpus (`kind_filter=None`, {total_chunks} chunks)", unfiltered),
        *_format_table(
            f"Production Filtered Scope (`kind_filter='experience_bullet'`, {bullet_chunks} chunks)", filtered
        ),
        "## Key Takeaways",
        "",
        f"- **Production filtered scope (`{bullet_chunks}` `experience_bullet` chunks):** All three modes tie at "
        f"`Recall@1 {f_hyb['recall_at_1']:.4f}`, `Recall@3 {f_hyb['recall_at_3']:.4f}`, `MRR {f_hyb['mrr']:.4f}`, "
        f"`NDCG@3 {f_hyb['ndcg_at_3']:.4f}` — the harder PT→EN synonym queries (`telas de pagamento e extrato fluxo "
        "unidirecional` and `testes de interface automatizados em times remotos multiplataforma`) land at `#2` "
        "because terms such as `extrato`, `unidirecional`, `remotos`, and `multiplataforma` are outside "
        "`CROSS_LINGUAL_SYNONYMS`.",
        f"- **Where Hybrid RRF wins over Dense-only:** On the unfiltered {total_chunks}-chunk corpus (including "
        "competing `skill_group` and `project` chunks), PT→EN query `concorrencia Jetpack Compose checkout StateFlow` "
        "ranks `skill:android_core` above the target bullet under TF-IDF cosine (`#2`), while BM25 ranks the target "
        f"bullet `#1` — RRF fusion breaks the tie in favor of the target (`MRR {u_hyb['mrr']:.4f}` vs "
        f"`{u_den['mrr']:.4f}`, `NDCG@3 {u_hyb['ndcg_at_3']:.4f}` vs `{u_den['ndcg_at_3']:.4f}`).",
        "- **Why `kind_filter='experience_bullet'` is enforced in tailoring:** Unfiltered EN→EN query "
        "`Android Keystore certificate pinning R8 ProGuard security` ranks `skill:security` `#1` across all modes, "
        "pushing `exp:cobalt_payments:cobalt_security` to `#2` — confirming why resume bullet retrieval filters by chunk kind.",
    ]
    if violations is not None:
        status = "PASS" if not violations else "FAIL"
        lines.extend(["", f"Ablation Gate: {status}"])
        lines.extend(f"- FAIL: {item}" for item in violations)
    return "\n".join(lines) + "\n"


def run_ablation(
    cases_path: Path = CASES_PATH,
    profile_path: Path = EXAMPLE_PROFILE_PATH,
    check: bool = False,
    min_recall_at_3: float = DEFAULT_MIN_RECALL_AT_3,
    min_mrr: float = DEFAULT_MIN_MRR,
) -> tuple[str, list[str]]:
    """Run deterministic BM25 vs Dense vs Hybrid RRF ablation and return (markdown, violations)."""
    cases, version, sha256 = _load_dataset(cases_path)
    profile = load_profile(profile_path)
    retriever = HybridRetriever.from_profile(profile, lang="en")
    total_chunks = len(retriever.chunks)
    bullet_chunks = sum(1 for chunk in retriever.chunks if chunk.kind == "experience_bullet")
    unfiltered = evaluate_scope(retriever, cases, kind_filter=None)
    filtered = evaluate_scope(retriever, cases, kind_filter="experience_bullet")
    violations = (
        check_ablation_gates(unfiltered, filtered, min_recall_at_3=min_recall_at_3, min_mrr=min_mrr) if check else []
    )
    report = _format_report(
        unfiltered,
        filtered,
        (version, sha256, total_chunks, bullet_chunks),
        violations if check else None,
    )
    return report, violations


def main() -> int:
    """CLI entrypoint for offline retrieval ablation evaluation."""
    parser = argparse.ArgumentParser(description="Run offline BM25 vs Dense vs Hybrid RRF retrieval ablation")
    parser.add_argument("--cases", default=None, help="Optional path to evaluation cases JSON")
    parser.add_argument("--write-report", default=None, help="Optional path to write Markdown ablation report")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if Hybrid RRF fails floors or regresses")
    parser.add_argument(
        "--min-recall-at-3", type=float, default=DEFAULT_MIN_RECALL_AT_3, help="Minimum Hybrid Recall@3 floor"
    )
    parser.add_argument("--min-mrr", type=float, default=DEFAULT_MIN_MRR, help="Minimum Hybrid MRR floor")
    args = parser.parse_args()

    cases_path = Path(args.cases) if args.cases else CASES_PATH
    report, violations = run_ablation(
        cases_path=cases_path,
        check=args.check,
        min_recall_at_3=args.min_recall_at_3,
        min_mrr=args.min_mrr,
    )
    print(report, end="")
    if args.write_report:
        out_path = Path(args.write_report)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
