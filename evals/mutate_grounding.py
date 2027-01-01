"""Isolated mutation testing gate for grounding, retrieval, filter, LLM, doctor, tailor, CLI, eval diff, and telemetry modules."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MIN_MUTATION_SCORE = 0.90


@dataclass(frozen=True)
class Mutant:
    """Targeted single-site mutation applied only inside an isolated temporary copy."""

    name: str
    target: str
    replacement: str
    critical: bool = True
    rel_path: str = "src/job_radar/grounding.py"
    pytest_target: str | None = None


MUTANTS: tuple[Mutant, ...] = (
    Mutant(
        "disable_scale_metric_check",
        "if (_is_scale_metric(norm) or has_comma) and norm not in allowed_nums and tok not in findings:",
        "if False and (_is_scale_metric(norm) or has_comma) and norm not in allowed_nums:",
        critical=True,
    ),
    Mutant(
        "disable_context_int_check",
        "    for match in CONTEXT_INT_RE.finditer(plain):",
        "    for match in ():",
        critical=True,
    ),
    Mutant(
        "disable_spelled_en_check",
        "    for match in SPELLED_METRIC_RE.findall(plain):",
        "    for match in ():",
        critical=True,
    ),
    Mutant(
        "disable_spelled_pt_check",
        "    for match in PT_SPELLED_METRIC_RE.findall(strip_accents(plain)):",
        "    for match in ():",
        critical=True,
    ),
    Mutant(
        "disable_ptbr_accent_folding",
        "    for match in PT_SPELLED_METRIC_RE.findall(strip_accents(plain)):",
        "    for match in PT_SPELLED_METRIC_RE.findall(plain):",
        critical=True,
    ),
    Mutant(
        "ignore_comma_numbers",
        '        has_comma = "," in tok',
        "        has_comma = False",
        critical=False,
    ),
    Mutant(
        "leak_metrics_todo",
        '    return {k: v for k, v in profile.items() if k != "metrics_todo"}',
        "    return dict(profile)",
        critical=True,
    ),
    Mutant(
        "disable_cross_company_audit",
        '    findings = [f"cross_company_metric:{company}:{tok}" for tok in bad]',
        "    findings = []",
        critical=True,
    ),
    Mutant(
        "disable_company_attribution_call",
        "            findings.extend(_audit_block(company, text, profile))",
        "            pass",
        critical=True,
    ),
    Mutant(
        "disable_scope_inflation_guard",
        'def detect_scope_inflation(claim_text: str, source_texts: list[str]) -> list[str]:\n    """Flag inflated ownership/leadership verbs absent from cited or company source text."""',
        'def detect_scope_inflation(claim_text: str, source_texts: list[str]) -> list[str]:\n    """Mutated noop."""\n    return []',
        critical=True,
    ),
    Mutant(
        "disable_founder_scope_check",
        "    has_founder_src = FOUNDER_SCOPE_RE.search(src_norm) is not None",
        "    has_founder_src = True",
        critical=True,
    ),
    Mutant(
        "disable_cited_scope_inflation",
        "    findings.extend(detect_scope_inflation(plain, cited_blobs))",
        "    pass",
        critical=True,
    ),
    Mutant(
        "disable_undeclared_skill_check",
        "        if pattern.search(plain) and not pattern.search(corpus_low):",
        "        if False:",
        critical=True,
    ),
    Mutant(
        "disable_invented_company_check",
        "    for match in AT_COMPANY_RE.finditer(plain):",
        "    for match in ():",
        critical=True,
    ),
    Mutant(
        "allow_unknown_company_block",
        '        return [f"unknown_company_block:{company}"]',
        "        return []",
        critical=False,
    ),
    Mutant(
        "disable_role_drift_guard",
        'def detect_role_drift(claim_text: str, source_texts: list[str]) -> list[str]:\n    """Flag inflated role/seniority titles or decade-level experience absent from source text."""',
        'def detect_role_drift(claim_text: str, source_texts: list[str]) -> list[str]:\n    """Mutated noop."""\n    return []',
        critical=True,
    ),
    Mutant(
        "disable_senior_drift_check",
        '    has_senior_src = re.search(r"\\b(?:senior|sr)\\b", src_norm) is not None',
        "    has_senior_src = True",
        critical=True,
    ),
    Mutant(
        "disable_years_drift_check",
        "    for match in DECADE_EXPERIENCE_RE.findall(claim_norm):",
        "    for match in ():",
        critical=True,
    ),
    Mutant(
        "disable_cited_role_drift",
        "    findings.extend(detect_role_drift(plain, cited_blobs))",
        "    pass",
        critical=True,
        pytest_target="tests/test_retrieval.py::test_role_and_years_drift_guard_en_and_pt",
    ),
    Mutant(
        "retrieval_invert_rrf_score",
        "            rrf = (1.0 / (RRF_K + b_rank)) + (1.0 / (RRF_K + v_rank))",
        "            rrf = -((1.0 / (RRF_K + b_rank)) + (1.0 / (RRF_K + v_rank)))",
        critical=True,
        rel_path="src/job_radar/retrieval.py",
    ),
    Mutant(
        "retrieval_disable_cross_lingual",
        "        expanded_query = expand_cross_lingual_query(query)",
        "        expanded_query = query",
        critical=True,
        rel_path="src/job_radar/retrieval.py",
        pytest_target="tests/test_retrieval.py::test_cross_lingual_retrieval_pt_en_synonyms",
    ),
    Mutant(
        "retrieval_leak_metrics_todo_chunk",
        "    return [\n        *_experience_chunks(profile, lang),\n        *_project_chunks(profile, lang),\n        *_skill_chunks(profile),\n    ]",
        '    return [\n        *_experience_chunks(profile, lang),\n        *_project_chunks(profile, lang),\n        *_skill_chunks(profile),\n        *[Chunk(f"todo:{i}", "todo", "", str(t)) for i, t in enumerate(profile.get("metrics_todo", []))],\n    ]',
        critical=True,
        rel_path="src/job_radar/retrieval.py",
        pytest_target="tests/test_retrieval.py::test_chunk_profile_excludes_metrics_todo_and_keeps_stable_ids",
    ),
    Mutant(
        "filters_drop_contract_models",
        "    contracts = _match_labels(CONTRACT_PATTERNS, blob)",
        "    contracts = ()",
        critical=True,
        rel_path="src/job_radar/filters.py",
    ),
    Mutant(
        "filters_drop_work_modes",
        "    modes = _match_labels(WORK_MODE_PATTERNS, blob)",
        "    modes = ()",
        critical=True,
        rel_path="src/job_radar/filters.py",
    ),
    Mutant(
        "filters_drop_overlap_signals",
        "    overlaps = _match_labels(OVERLAP_PATTERNS, blob)",
        "    overlaps = ()",
        critical=True,
        rel_path="src/job_radar/filters.py",
    ),
    Mutant(
        "filters_url_disable_scheme_allowlist",
        "    if parsed.scheme.lower() not in _ALLOWED_URL_SCHEMES:",
        "    if False:",
        critical=True,
        rel_path="src/job_radar/filters.py",
        pytest_target="tests/test_job_engine.py::test_sanitize_http_url_allows_clean_http_and_rejects_unsafe",
    ),
    Mutant(
        "filters_url_disable_unsafe_char_check",
        "    if not isinstance(raw_url, str) or not raw_url or _UNSAFE_URL_CHARS_RE.search(raw_url):",
        "    if not isinstance(raw_url, str) or not raw_url:",
        critical=True,
        rel_path="src/job_radar/filters.py",
        pytest_target="tests/test_job_engine.py::test_sanitize_http_url_allows_clean_http_and_rejects_unsafe",
    ),
    Mutant(
        "filters_url_allow_userinfo",
        "    if parsed.username is not None or parsed.password is not None:",
        "    if False:",
        critical=True,
        rel_path="src/job_radar/filters.py",
        pytest_target="tests/test_job_engine.py::test_sanitize_http_url_allows_clean_http_and_rejects_unsafe",
    ),
    Mutant(
        "llm_redact_disable_query_param",
        '    cleaned = _SECRET_QUERY_RE.sub(r"\\1[REDACTED]", text)',
        "    cleaned = text",
        critical=True,
        rel_path="src/job_radar/llm.py",
        pytest_target="tests/test_llm_and_tailor.py::test_redact_secrets_strips_keys_and_bearer_tokens",
    ),
    Mutant(
        "llm_redact_disable_bearer",
        '    cleaned = _BEARER_RE.sub(r"\\1[REDACTED]", cleaned)',
        "    cleaned = cleaned",
        critical=True,
        rel_path="src/job_radar/llm.py",
        pytest_target="tests/test_llm_and_tailor.py::test_redact_secrets_strips_keys_and_bearer_tokens",
    ),
    Mutant(
        "llm_redact_disable_webhook_bot_paths",
        '    cleaned = _TELEGRAM_BOT_RE.sub(r"\\1[REDACTED]", cleaned)\n    return _DISCORD_WEBHOOK_RE.sub(r"\\1[REDACTED]", cleaned)',
        "    return cleaned",
        critical=True,
        rel_path="src/job_radar/llm.py",
        pytest_target="tests/test_llm_and_tailor.py::test_redact_secrets_strips_keys_and_bearer_tokens",
    ),
    Mutant(
        "doctor_ignore_missing_tables",
        "    if missing:",
        "    if False:",
        critical=True,
        rel_path="src/job_radar/doctor.py",
        pytest_target="tests/test_doctor.py::test_doctor_fails_on_partial_sqlite_schema",
    ),
    Mutant(
        "doctor_ignore_unwritable_data_dir",
        "        writable = os.access(data_dir, os.W_OK)",
        "        writable = True",
        critical=True,
        rel_path="src/job_radar/doctor.py",
        pytest_target="tests/test_doctor.py::test_doctor_fails_on_unwritable_data_dir",
    ),
    Mutant(
        "doctor_json_ignore_required_fail",
        '    """Format doctor results as deterministic, strictly redacted JSON and compute pass status."""\n    passed = all(c.status != "FAIL" for c in checks if c.required)',
        '    """Format doctor results as deterministic, strictly redacted JSON and compute pass status."""\n    passed = True',
        critical=True,
        rel_path="src/job_radar/doctor.py",
        pytest_target="tests/test_doctor.py::test_doctor_formats_fail_when_required_check_fails",
    ),
    Mutant(
        "tailor_disable_grounding_hard_block",
        '            attrs["violations"] = len(unauthorized)\n            if unauthorized:\n                raise ValueError(f"Fact audit failed! Unauthorized facts: {unauthorized}")',
        '            attrs["violations"] = len(unauthorized)\n            if False:\n                raise ValueError(f"Fact audit failed! Unauthorized facts: {unauthorized}")',
        critical=True,
        rel_path="src/job_radar/tailor.py",
        pytest_target="tests/test_llm_and_tailor.py::test_tailor_for_job_traced_blocks_ungrounded_before_pdf",
    ),
    Mutant(
        "radar_post_alert_disable_redaction",
        '        logger.warning("Alert delivery failed (%s): %s", target, redact_secrets(str(exc)))',
        '        logger.warning("Alert delivery failed (%s): %s", target, str(exc))',
        critical=True,
        rel_path="src/job_radar/radar_vagas.py",
        pytest_target="tests/test_cli_smoke.py::test_send_alerts_redacts_telegram_and_discord_tokens",
    ),
    Mutant(
        "radar_status_disable_uninit_db_guard",
        '    """Print current CRM summary and top 10 tracked jobs."""\n    db_file = _db_path()\n    if not db_file.exists() or not db_file.is_file():',
        '    """Print current CRM summary and top 10 tracked jobs."""\n    db_file = _db_path()\n    if False:',
        critical=True,
        rel_path="src/job_radar/radar_vagas.py",
        pytest_target="tests/test_cli_status_funnel.py::test_cli_status_and_funnel_json_on_uninitialized_db",
    ),
    Mutant(
        "grounding_rules_disable_unicode_normalization",
        '    visible = "".join(ch for ch in folded if unicodedata.category(ch) != "Cf")\n    return visible.translate(_HOMOGLYPH_MAP)',
        "    return text",
        critical=True,
        rel_path="src/job_radar/grounding_rules.py",
        pytest_target="tests/test_red_team_injection.py::test_grounding_blocks_zero_width_fullwidth_and_homoglyph_evasion",
    ),
    Mutant(
        "llm_redact_disable_underscore_env_prefix",
        "((?:[A-Za-z0-9]+_)*(?:api_?key|access_token|bot_token|auth_token|secret_key|token|key)",
        "((?:api_?key|access_token|bot_token|auth_token|secret_key|token|key)",
        critical=True,
        rel_path="src/job_radar/llm.py",
        pytest_target="tests/test_red_team_injection.py::test_redact_secrets_strips_env_var_keys_and_tokens",
    ),
    Mutant(
        "llm_disable_source_id_allowlist",
        "        if sid not in allowed:",
        "        if False:",
        critical=True,
        rel_path="src/job_radar/llm.py",
        pytest_target="tests/test_red_team_injection.py::test_source_id_allowlist_blocks_spoofed_and_metrics_todo_in_llm",
    ),
    Mutant(
        "tailor_disable_source_id_allowlist",
        "        validate_selected_source_ids(selected_ids, allowed)",
        "        pass",
        critical=True,
        rel_path="src/job_radar/tailor.py",
        pytest_target="tests/test_red_team_injection.py::test_tailor_blocks_spoofed_and_metrics_todo_source_ids_before_pdf",
    ),
    Mutant(
        "diff_evals_disable_f1_regression",
        '    if float(curr_fact["f1"]) < float(base_fact["f1"]) - tolerance:',
        "    if False:",
        critical=True,
        rel_path="evals/diff_evals.py",
        pytest_target="tests/test_eval_diff.py::test_f1_regression_fails_and_respects_tolerance",
    ),
    Mutant(
        "diff_evals_disable_fpr_regression",
        '    if float(curr_fact["fpr"]) > float(base_fact["fpr"]) + tolerance:',
        "    if False:",
        critical=True,
        rel_path="evals/diff_evals.py",
        pytest_target="tests/test_eval_diff.py::test_fpr_regression_fails_and_respects_tolerance",
    ),
    Mutant(
        "diff_evals_disable_critical_escapes",
        '    escapes = curr_fact["critical_escapes"]\n    if escapes:',
        '    escapes = curr_fact["critical_escapes"]\n    if False:',
        critical=True,
        rel_path="evals/diff_evals.py",
        pytest_target="tests/test_eval_diff.py::test_critical_escape_fails_even_when_rates_match",
    ),
    Mutant(
        "diff_evals_disable_missing_key_fail_closed",
        '    errors = validate_report(baseline, "baseline") + validate_report(current, "current")\n    if errors:',
        '    errors = validate_report(baseline, "baseline") + validate_report(current, "current")\n    if False:',
        critical=True,
        rel_path="evals/diff_evals.py",
        pytest_target="tests/test_eval_diff.py::test_missing_keys_and_invalid_types_fail_closed",
    ),
    Mutant(
        "telemetry_disable_required_stages",
        "        if stage not in seen_names:",
        "        if False:",
        critical=True,
        rel_path="src/job_radar/telemetry.py",
        pytest_target="tests/test_telemetry.py::test_validate_spans_missing_stage_fail_closed_and_empty",
    ),
    Mutant(
        "telemetry_disable_duration_validation",
        "    if not math.isfinite(value) or value < 0.0:",
        "    if False:",
        critical=True,
        rel_path="src/job_radar/telemetry.py",
        pytest_target="tests/test_telemetry.py::test_validate_spans_rejects_invalid_duration_and_status",
    ),
    Mutant(
        "telemetry_disable_leakage_guard",
        "    issues.extend(_validate_span_leakage(span, label))",
        "    pass",
        critical=True,
        rel_path="src/job_radar/telemetry.py",
        pytest_target="tests/test_telemetry.py::test_validate_spans_rejects_secret_and_local_path_leakage",
    ),
    Mutant(
        "telemetry_disable_status_rejection",
        '    if span["status"] not in VALID_SPAN_STATUSES:',
        "    if False:",
        critical=True,
        rel_path="src/job_radar/telemetry.py",
        pytest_target="tests/test_telemetry.py::test_validate_spans_rejects_invalid_duration_and_status",
    ),
    Mutant(
        "telemetry_disable_invalid_jsonl_error",
        '            raise ValueError(f"Invalid JSONL trace line {lineno} in {target.name}: {exc.msg}") from None',
        "            continue",
        critical=True,
        rel_path="src/job_radar/telemetry.py",
        pytest_target="tests/test_telemetry.py::test_load_spans_jsonl_invalid_lines_and_cli_trace_check",
    ),
    Mutant(
        "llm_openai_disable_secret_redaction",
        (
            '                return str(resp.json()["choices"][0]["message"]["content"])\n'
            "        except httpx.HTTPError as exc:\n"
            "            raise httpx.HTTPError(redact_secrets(str(exc))) from None"
        ),
        (
            '                return str(resp.json()["choices"][0]["message"]["content"])\n'
            "        except httpx.HTTPError as exc:\n"
            "            raise httpx.HTTPError(str(exc)) from None"
        ),
        critical=True,
        rel_path="src/job_radar/llm.py",
        pytest_target="tests/test_llm_providers_mock.py::test_cloud_provider_redacts_secrets_in_httpx_error_message",
    ),
    Mutant(
        "llm_gemini_disable_secret_redaction",
        (
            '                return str(candidates[0]["content"]["parts"][0]["text"])\n'
            "        except httpx.HTTPError as exc:\n"
            "            raise httpx.HTTPError(redact_secrets(str(exc))) from None"
        ),
        (
            '                return str(candidates[0]["content"]["parts"][0]["text"])\n'
            "        except httpx.HTTPError as exc:\n"
            "            raise httpx.HTTPError(str(exc)) from None"
        ),
        critical=True,
        rel_path="src/job_radar/llm.py",
        pytest_target="tests/test_llm_providers_mock.py::test_cloud_provider_redacts_secrets_in_httpx_error_message",
    ),
    Mutant(
        "retrieval_openai_embed_disable_secret_redaction",
        (
            '                data = resp.json().get("data", [])\n'
            "        except httpx.HTTPError as exc:\n"
            "            from .llm import redact_secrets\n\n"
            "            raise httpx.HTTPError(redact_secrets(str(exc))) from None"
        ),
        (
            '                data = resp.json().get("data", [])\n'
            "        except httpx.HTTPError as exc:\n"
            "            from .llm import redact_secrets\n\n"
            "            raise httpx.HTTPError(str(exc)) from None"
        ),
        critical=True,
        rel_path="src/job_radar/retrieval.py",
        pytest_target="tests/test_embedding_providers_mock.py::test_embedding_provider_redacts_secrets_in_httpx_error_message",
    ),
    Mutant(
        "retrieval_gemini_embed_disable_secret_redaction",
        (
            '                embeddings = resp.json().get("embeddings", [])\n'
            "        except httpx.HTTPError as exc:\n"
            "            from .llm import redact_secrets\n\n"
            "            raise httpx.HTTPError(redact_secrets(str(exc))) from None"
        ),
        (
            '                embeddings = resp.json().get("embeddings", [])\n'
            "        except httpx.HTTPError as exc:\n"
            "            from .llm import redact_secrets\n\n"
            "            raise httpx.HTTPError(str(exc)) from None"
        ),
        critical=True,
        rel_path="src/job_radar/retrieval.py",
        pytest_target="tests/test_embedding_providers_mock.py::test_embedding_provider_redacts_secrets_in_httpx_error_message",
    ),
)


def _stage_copy(dest: Path) -> None:
    for folder in ("src", "evals", "examples", "tests"):
        shutil.copytree(REPO_ROOT / folder, dest / folder)
    shutil.copy2(REPO_ROOT / "pyproject.toml", dest / "pyproject.toml")


def _run_check_in(workdir: Path, pytest_target: str | None = None) -> int:
    env = {**os.environ, "PYTHONPATH": str(workdir / "src")}
    if pytest_target:
        cmd = [sys.executable, "-m", "pytest", "-q", "-o", "addopts=", pytest_target]
    else:
        cmd = [sys.executable, str(workdir / "evals" / "run_evals.py")]
    proc = subprocess.run(
        cmd,
        cwd=str(workdir),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return proc.returncode


def _apply_and_test(mutant: Mutant, sources: dict[str, str]) -> tuple[bool, int]:
    original_source = sources[mutant.rel_path]
    count = original_source.count(mutant.target)
    if count != 1:
        raise RuntimeError(f"Mutant '{mutant.name}' expected 1 match in {mutant.rel_path}, found {count}.")
    mutated_source = original_source.replace(mutant.target, mutant.replacement, 1)
    with tempfile.TemporaryDirectory(prefix="job_radar_mut_") as tmp:
        workdir = Path(tmp)
        _stage_copy(workdir)
        target_file = workdir / mutant.rel_path
        target_file.write_text(mutated_source, encoding="utf-8")
        rc = _run_check_in(workdir, mutant.pytest_target)
    return rc != 0, rc


def _format_summary(results: list[tuple[Mutant, bool, int]]) -> tuple[str, bool]:
    killed = sum(1 for _, is_killed, _ in results if is_killed)
    total = len(results)
    score = killed / total if total else 0.0
    critical_survivors = [m.name for m, is_killed, _ in results if m.critical and not is_killed]
    lines = [
        "# Mutation Test Report",
        "",
        "| Mutant | Target | Gate | Critical | Result | Exit |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for mutant, is_killed, rc in results:
        label = "KILLED" if is_killed else "SURVIVED"
        gate = "pytest" if mutant.pytest_target else "evals"
        lines.append(
            f"| `{mutant.name}` | `{Path(mutant.rel_path).name}` | {gate} | {'yes' if mutant.critical else 'no'} | {label} | {rc} |"
        )
    lines.extend(
        [
            "",
            f"- **Mutation Score:** {killed}/{total} ({score * 100:.1f}%) — threshold `>= {MIN_MUTATION_SCORE * 100:.0f}%`",
            f"- **Critical Survivors:** {len(critical_survivors)}"
            + (f" ({', '.join(critical_survivors)})" if critical_survivors else ""),
        ]
    )
    passed = score >= MIN_MUTATION_SCORE and not critical_survivors
    return "\n".join(lines) + "\n", passed


def main() -> int:
    """Verify baseline passes in temp copy, run all isolated mutants, enforce score >= 90%."""
    parser = argparse.ArgumentParser(
        description="Run isolated mutation testing across grounding, retrieval, filters, llm, doctor, tailor, CLI, eval diff, and telemetry"
    )
    parser.add_argument("--markdown-out", default=None, help="Optional path to write markdown summary")
    args = parser.parse_args()

    sources = {rel: (REPO_ROOT / rel).read_text(encoding="utf-8") for rel in sorted({m.rel_path for m in MUTANTS})}
    pytest_targets = sorted({m.pytest_target for m in MUTANTS if m.pytest_target})

    with tempfile.TemporaryDirectory(prefix="job_radar_mut_base_") as tmp:
        workdir = Path(tmp)
        _stage_copy(workdir)
        base_rc = _run_check_in(workdir)
        if base_rc != 0:
            print(f"Baseline evals failed inside isolated copy (exit {base_rc}); aborting.", file=sys.stderr)
            return 2
        for target in pytest_targets:
            pt_rc = _run_check_in(workdir, target)
            if pt_rc != 0:
                print(f"Baseline pytest target '{target}' failed (exit {pt_rc}); aborting.", file=sys.stderr)
                return 2

    results = [(m, *_apply_and_test(m, sources)) for m in MUTANTS]
    report, passed = _format_summary(results)
    print(report, end="")
    if args.markdown_out:
        out_path = Path(args.markdown_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
