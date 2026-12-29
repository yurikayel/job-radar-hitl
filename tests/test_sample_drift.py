"""Deterministic CI guard ensuring committed sample reports stay synced with live eval runners."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EVALS_DIR = REPO_ROOT / "evals"
SAMPLES_DIR = REPO_ROOT / "examples" / "output"


def _norm_lf(text: str) -> str:
    return text.replace("\r\n", "\n")


def test_ablation_sample_matches_current_output() -> None:
    """Committed ablation_sample.md must match live run_ablation() byte-for-byte (LF-normalized)."""
    if str(EVALS_DIR) not in sys.path:
        sys.path.insert(0, str(EVALS_DIR))
    from ablate_retrieval import run_ablation

    expected, violations = run_ablation(check=False)
    assert violations == []
    committed = (SAMPLES_DIR / "ablation_sample.md").read_text(encoding="utf-8")
    assert _norm_lf(committed) == _norm_lf(expected), (
        "examples/output/ablation_sample.md drifted; regenerate with: "
        "python evals/ablate_retrieval.py --write-report examples/output/ablation_sample.md"
    )


def test_red_team_sample_matches_current_output() -> None:
    """Committed red_team_sample.md must match live red-team report byte-for-byte (LF-normalized)."""
    if str(EVALS_DIR) not in sys.path:
        sys.path.insert(0, str(EVALS_DIR))
    from red_team_prompt_injection import format_red_team_report, run_red_team_suite

    expected = format_red_team_report(run_red_team_suite())
    committed = (SAMPLES_DIR / "red_team_sample.md").read_text(encoding="utf-8")
    assert _norm_lf(committed) == _norm_lf(expected), (
        "examples/output/red_team_sample.md drifted; regenerate with: "
        "python evals/red_team_prompt_injection.py --write-report examples/output/red_team_sample.md"
    )
