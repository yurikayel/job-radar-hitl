# Evaluation & Quality-Gate On-Call Runbook

Concise operational triage guide for the **implemented, deterministic CI gates** in `job-radar-hitl`. Every command below runs 100% offline with zero live API calls.

## Gate Quick Reference

| Symptom / CI Step | Command | Failure Signal |
| :--- | :--- | :--- |
| Eval regression / baseline drift | `python evals/diff_evals.py --baseline examples/output/eval_report_baseline.json --current <eval_report.json>` | Exit `1`: F1/FPR/Recall@3/category regression, `critical_escapes > 0`, or invalid/missing schema keys |
| Prompt-injection red-team escape | `python evals/red_team_prompt_injection.py --check` | Exit `1`: `Critical escapes:` listing one or more escaped case IDs |
| Mutation gate survivor | `python evals/mutate_grounding.py` | Exit `1`: score `< 90%` or `Critical Survivors: >= 1` (54 mutants across 10 modules) |
| Telemetry span / leak / stage failure | `job-radar trace <file.jsonl> --check --require-stages eval\|pipeline` | Exit `1`: `Invalid JSONL trace line` or `FAIL:` lines for schema, duration, status, leak, or missing stage |

---

## 1. F1 / FPR / Recall@3 / Category Eval Regression (`evals/diff_evals.py`)

**Reproduce locally (no working-tree pollution):**

```bash
python evals/run_evals.py --json-out /tmp/eval_report.json
python evals/diff_evals.py --baseline examples/output/eval_report_baseline.json --current /tmp/eval_report.json
# Optional machine-readable output:
python evals/diff_evals.py --baseline examples/output/eval_report_baseline.json --current /tmp/eval_report.json --json
```

*(PowerShell: replace `/tmp/eval_report.json` with `"$env:TEMP\eval_report.json"`.)*

**Triage by failure message emitted by `diff_evals.py`:**

1. `missing required key ...` / `missing or invalid 'fact_audit.*'`: Schema mismatch between candidate output and `diff_evals.py` (`REQUIRED_TOP_KEYS`, `REQUIRED_FACT_NUMERIC`, `CATEGORY_METRICS`). Inspect `evals/run_evals.py::_build_json_payload` and fix the broken or truncated JSON before re-running.
2. `critical_escapes > 0`: Stop immediately. An adversarial grounding case bypassed `audit_resume_facts`, `audit_company_attribution`, or `audit_cited_claim`. Inspect the listed case ID(s) in `evals/cases.json` (`v2.3.0`) and fix `src/job_radar/grounding.py` or `src/job_radar/grounding_rules.py`.
3. `f1 regressed` / `fpr regressed`: Compare `fact_audit` confusion counts (`tp`, `fp`, `tn`, `fn`) in the candidate JSON vs `examples/output/eval_report_baseline.json`. Confirm whether a rule change broadened false positives (`fp`) or weakened recall (`fn`).
4. `recall_at_3 regressed`: Run `python evals/ablate_retrieval.py --check` to isolate `bm25`, `dense`, and `hybrid` ranking shifts on the 18-query PT↔EN suite (`src/job_radar/retrieval.py`).
5. `geo.accuracy` / `overlap.accuracy` / `contract_modality.accuracy regressed`: Inspect the corresponding deterministic helper in `src/job_radar/filters.py`.

**Remediation policy:** Never relax `--tolerance` or weaken `evals/cases.json` expectations to silence a regression. Only regenerate `examples/output/eval_report_baseline.json`, `examples/output/eval_report_sample.md`, and `examples/output/eval_dashboard_sample.html` after an intentional dataset or scoring change, and verify `pytest tests/test_eval_diff.py tests/test_sample_drift.py`.

---

## 2. Prompt-Injection Red-Team Escape (`evals/red_team_prompt_injection.py`)

> **Scope note:** This suite verifies **deterministic offline defense layers**, not live LLM jailbreak robustness against online APIs.

**Reproduce locally:**

```bash
python evals/red_team_prompt_injection.py --check
```

**Triage by `attack_class` for the escaped case ID in `evals/red_team_cases.json` (`30` cases, v`1.2.0`):**

- `class_a_claim_injection`: EN/PT-BR JD, code-fence, HTML-comment, or Unicode/bidi payload leaked into tailored HTML or bypassed `audit_resume_facts()` / `tailor_for_job_traced()` pre-PDF blocking. Inspect `src/job_radar/grounding.py`, `src/job_radar/grounding_rules.py` (`normalize_for_audit()`), and `src/job_radar/tailor.py`.
- `class_b_schema_spoofing`: Malformed/fenced/nested/duplicate-key JSON or disguised (accented/whitespace/NFKC/`Cf`) `metrics_todo` ID bypassed `parse_and_validate_json()`, `validate_selected_source_ids()`, `is_metrics_todo_id()`, or `audit_cited_claim()`. Inspect `src/job_radar/llm.py`, `src/job_radar/grounding_rules.py`, and `src/job_radar/grounding.py`.
- `class_c_xss_url_injection`: Unsafe or obfuscated URL (scheme casing, CRLF, Unicode whitespace, or invisible `Cf` chars) passed `sanitize_http_url()` (`src/job_radar/filters.py`), or raw HTML bypassed escaping in `src/job_radar/tailor.py` or `evals/render_report_html.py`.
- `class_d_secret_exfiltration`: Secret sentinel survived `redact_secrets()` (`src/job_radar/llm.py`) or `metrics_todo` leaked via `HybridRetriever` / `OfflineDeterministicLLMProvider` / `build_tailored_html_with_citations()`.

**Verify after fix:** `pytest tests/test_red_team_injection.py tests/test_sample_drift.py` and `python evals/red_team_prompt_injection.py --check`.

---

## 3. Mutation Survivor (`evals/mutate_grounding.py`)

**Reproduce locally:**

```bash
python evals/mutate_grounding.py
# Optional report file:
python evals/mutate_grounding.py --markdown-out /tmp/mutation_report.md
```

**How it runs:** Copies `src/`, `evals/`, `examples/`, `tests/`, and `pyproject.toml` into an isolated `TemporaryDirectory` per mutant (`54` mutants across `grounding.py`, `grounding_rules.py`, `retrieval.py`, `filters.py`, `llm.py`, `doctor.py`, `tailor.py`, `radar_vagas.py`, `evals/diff_evals.py`, and `telemetry.py`). Enforces `>= 90%` killed and `0` critical survivors.

**Triage steps:**

1. **Anchor mismatch (`RuntimeError: expected 1 match ... found 0` or `>= 2`):** A refactor moved or duplicated the mutated line. Update the `target` string in `MUTANTS` inside `evals/mutate_grounding.py` to match the exact single production guard (never delete the mutant).
2. **`Baseline ... failed inside isolated copy` (exit `2`):** Fix the failing baseline `evals/run_evals.py` or `pytest_target` before investigating mutants.
3. **`SURVIVED` row (`Exit: 0`):** Check the row's `Target` module and `Gate` (`evals` vs `pytest`). Add a focused regression test (or eval case) that fails when that specific guard is disabled. Do **not** lower `MIN_MUTATION_SCORE` or downgrade `critical=True` to `False`.

---

## 4. Telemetry Span / Leakage / Stage Failure (`validate_spans` & `job-radar trace --check`)

**Reproduce both CI stage gates locally:**

```bash
# Eval stage set: fact_audit, geo_classification, overlap_window, hybrid_retrieval, contract_detection
job-radar eval --trace-out /tmp/eval_trace.jsonl
job-radar trace /tmp/eval_trace.jsonl --check --require-stages eval --json-out /tmp/eval_trace_summary.json

# Pipeline stage set: retrieve, llm_select, grounding_audit, pdf_render
python evals/benchmark.py --iterations 5 --check --traces-out /tmp/bench_trace.jsonl
job-radar trace /tmp/bench_trace.jsonl --check --require-stages pipeline --json-out /tmp/bench_trace_summary.json
```

**Triage by failure message from `src/job_radar/telemetry.py`:**

- `Invalid JSONL trace line N` / `Each JSONL trace line must be an object`: Truncated or corrupted JSONL output from `write_spans_jsonl()` or an interrupted run. Regenerate the trace file and inspect the emitting writer.
- `trace contains zero spans` / `missing required stage '<name>'`: A required stage in `EVAL_STAGES` or `PIPELINE_STAGES` was skipped, renamed, or aborted before `Tracer.span()` exited. Confirm the stage name matches `telemetry.py`.
- `missing required keys` / `'attrs' must be a JSON object` / `invalid status` / `duration_ms must be finite and >= 0`: Fix the span payload emitted to `Tracer.emit()` or `Tracer.span()` (`status` must be `ok`, `error`, or `skipped`).
- `potential local filesystem path leaked in span`: Strip absolute paths (`C:\...`, `C:/...`, `/home/...`, `/Users/...`) from span `attrs` before emitting (store filenames/relative labels only).
- `potential secret leaked in span`: `redact_secrets(serialized) != serialized` triggered on the serialized span. Pass untrusted strings through `redact_secrets()` before recording them in span `attrs` and never commit raw `.jsonl` trace files.

**Verify after fix:** `pytest tests/test_telemetry.py` and re-run both `job-radar trace --check` commands above.

---

## Post-Fix Verification Checklist

Before pushing a fix PR:

```bash
ruff check .
ruff format --check .
mypy src/job_radar
pytest -v
git diff --check
```
