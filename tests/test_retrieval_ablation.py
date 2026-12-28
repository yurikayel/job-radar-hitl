"""Unit tests for retrieval ablation metrics, mode switching, determinism, and gate checks."""

from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from job_radar.retrieval import HybridRetriever
from job_radar.tailor import load_profile

REPO_ROOT = Path(__file__).resolve().parents[1]
ABLATION_SCRIPT = REPO_ROOT / "evals" / "ablate_retrieval.py"


def _load_ablation_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("ablate_retrieval", ABLATION_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ablate = _load_ablation_module()


def test_compute_rank_metrics_exact_values() -> None:
    """Verify Recall@1, Recall@3, MRR, and NDCG@3 for ranks 1, 2, 3, miss, and empty."""
    assert ablate.compute_rank_metrics([]) == {
        "count": 0.0,
        "recall_at_1": 0.0,
        "recall_at_3": 0.0,
        "mrr": 0.0,
        "ndcg_at_3": 0.0,
    }
    r1 = ablate.compute_rank_metrics([1])
    assert r1 == {"count": 1.0, "recall_at_1": 1.0, "recall_at_3": 1.0, "mrr": 1.0, "ndcg_at_3": 1.0}
    r2 = ablate.compute_rank_metrics([2])
    assert r2["recall_at_1"] == 0.0 and r2["recall_at_3"] == 1.0
    assert math.isclose(r2["mrr"], 0.5)
    assert math.isclose(r2["ndcg_at_3"], 1.0 / math.log2(3))
    r3 = ablate.compute_rank_metrics([3])
    assert r3["recall_at_1"] == 0.0 and r3["recall_at_3"] == 1.0
    assert math.isclose(r3["mrr"], 1.0 / 3.0)
    assert math.isclose(r3["ndcg_at_3"], 1.0 / math.log2(4))
    miss = ablate.compute_rank_metrics([0])
    assert miss == {"count": 1.0, "recall_at_1": 0.0, "recall_at_3": 0.0, "mrr": 0.0, "ndcg_at_3": 0.0}
    mixed = ablate.compute_rank_metrics([1, 2, 3, 0])
    assert math.isclose(mixed["recall_at_1"], 0.25)
    assert math.isclose(mixed["recall_at_3"], 0.75)
    assert math.isclose(mixed["mrr"], (1.0 + 0.5 + 1.0 / 3.0) / 4.0)
    assert math.isclose(mixed["ndcg_at_3"], (1.0 + 1.0 / math.log2(3) + 0.5) / 4.0)


def test_retriever_mode_switching_and_invalid_mode() -> None:
    """Confirm real HybridRetriever supports bm25, dense/vector, hybrid, and rejects unknown modes."""
    profile = load_profile(REPO_ROOT / "examples" / "profile.example.yaml")
    retriever = HybridRetriever.from_profile(profile, lang="en")
    query = "concorrencia Jetpack Compose checkout StateFlow"
    bm25_top = retriever.retrieve(query, top_k=3, mode="bm25")
    dense_top = retriever.retrieve(query, top_k=3, mode="dense")
    vector_top = retriever.retrieve(query, top_k=3, mode="vector")
    hybrid_top = retriever.retrieve(query, top_k=3, mode="hybrid")
    assert bm25_top[0].source_id == "exp:acme_fintech:acme_compose_state"
    assert dense_top[0].source_id == "skill:android_core"
    assert [item.source_id for item in dense_top] == [item.source_id for item in vector_top]
    assert hybrid_top[0].source_id == "exp:acme_fintech:acme_compose_state"
    with pytest.raises(ValueError, match="Unsupported retrieval mode"):
        retriever.retrieve(query, top_k=3, mode="unknown")


def test_classify_query_language_splits_bilingual_cases() -> None:
    """Verify EN->EN and PT->EN query classification stays deterministic."""
    assert ablate.classify_query_language("Jetpack Compose checkout StateFlow MVI JUnit") == "en_en"
    assert ablate.classify_query_language("seguranca pagamentos Android Keystore") == "pt_en"
    assert ablate.classify_query_language("banco de dados SQLite sincronizacao REST checkout") == "pt_en"


def test_ablation_harness_is_deterministic_and_check_fails_on_bad_floor() -> None:
    """Confirm identical repeated reports and clean non-zero exit on synthetic impossible floors."""
    report_a, violations_a = ablate.run_ablation(check=True)
    report_b, violations_b = ablate.run_ablation(check=True)
    assert report_a == report_b
    assert violations_a == [] and violations_b == []
    assert "LocalTfidfEmbeddingProvider" in report_a
    assert "Ablation Gate: PASS" in report_a

    proc = subprocess.run(
        [sys.executable, str(ABLATION_SCRIPT), "--check", "--min-mrr", "0.99"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "Ablation Gate: FAIL" in proc.stdout
    assert "unfiltered: Hybrid MRR" in proc.stdout


def test_check_ablation_gates_detects_baseline_regression() -> None:
    """Verify gate helper catches Hybrid regressing below a single-mode baseline."""
    regressed_scope = {
        "overall": {
            "bm25": {"recall_at_3": 1.0, "mrr": 0.95, "ndcg_at_3": 0.96},
            "dense": {"recall_at_3": 0.8, "mrr": 0.80, "ndcg_at_3": 0.82},
            "hybrid": {"recall_at_3": 1.0, "mrr": 0.90, "ndcg_at_3": 0.92},
        }
    }
    passing_scope = {
        "overall": {
            "bm25": {"recall_at_3": 1.0, "mrr": 1.0, "ndcg_at_3": 1.0},
            "dense": {"recall_at_3": 1.0, "mrr": 1.0, "ndcg_at_3": 1.0},
            "hybrid": {"recall_at_3": 1.0, "mrr": 1.0, "ndcg_at_3": 1.0},
        }
    }
    issues = ablate.check_ablation_gates(regressed_scope, passing_scope, min_recall_at_3=1.0, min_mrr=0.85)
    assert any("regressed below baseline" in issue and "mrr" in issue for issue in issues)
    assert any("regressed below baseline" in issue and "ndcg_at_3" in issue for issue in issues)
