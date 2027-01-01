# Architecture — `job-radar-hitl`

`job-radar-hitl` is a **local-first, human-in-the-loop** job discovery, hybrid RAG resume tailoring, anti-hallucination grounding, and deterministic evaluation engine. It is intentionally built so that **every core capability, test suite, evaluation dataset, and mutation gate runs 100% offline and deterministically in CI** with zero GPUs and zero paid API calls.

## End-to-End Pipeline

```mermaid
flowchart LR
    Ingest["Ingest (Async httpx)\nfetchers.py + filters.py + db.py"]
    RAG["Hybrid RAG (BM25 + Cosine + RRF)\nretrieval.py"]
    LLM["Structured LLMProvider\n(JSON Schema + Fallback)\nllm.py"]
    Gate["Grounding Gate\n(Block / Company / Role / PT-BR)\ngrounding.py + grounding_rules.py"]
    Telemetry["Telemetry JSONL + Eval Harness\ntelemetry.py + evals/"]
    Artifact["1-Page ATS HTML / PDF\ntailor.py (HITL Review)"]
    Blocked["Hard ValueError\nOutput Blocked"]

    Ingest -->|"Typed FetchResult + ContractProfile"| RAG
    RAG -->|"Cited chunks (source_id, no metrics_todo)"| LLM
    LLM -->|"Validated JSON selection"| Gate
    RAG -->|"Literal source corpus"| Gate
    Gate -->|"Pass"| Artifact
    Gate -->|"Violation"| Blocked
    RAG -.->|"retrieve span"| Telemetry
    LLM -.->|"llm_select span"| Telemetry
    Gate -.->|"grounding_audit span"| Telemetry
    Artifact -.->|"pdf_render span"| Telemetry
```

## Module Responsibilities

| Stage | Module(s) | Responsibility |
| :--- | :--- | :--- |
| **Ingest & Scoring** | `src/job_radar/fetchers.py`, `src/job_radar/filters.py`, `src/job_radar/db.py`, `src/job_radar/schema.sql` | Async `httpx` pollers for public ATS APIs (Greenhouse, Lever, Ashby) and remote boards returning typed `FetchResult` / `FetchReport` diagnostics (`timeout`, `rate_limited`, `http_*`, `invalid_json`, `unsupported_provider`). Deterministic geo eligibility, hard blockers, `ContractProfile` (PT↔EN `CLT`/`PJ`/`B2B`/`EOR`, `REMOTE`/`HYBRID`/`ONSITE`, `UTC-3`/overlap), dedup hashing, and local SQLite CRM persistence. |
| **Hybrid RAG** | `src/job_radar/retrieval.py` | Chunks verified profile sections (`experiences`, `projects`, `skills` — strictly excluding `metrics_todo`) with stable `source_id` keys. Applies lightweight PT↔EN synonym expansion, scores via pure-Python `BM25Index` + L2-normalized cosine similarity, and fuses rankings with Reciprocal Rank Fusion (`RRF_K = 60`). Exposes `mode` (`hybrid`, `bm25`, `dense`/`vector`) on `HybridRetriever.retrieve()` so ablations reuse the real ranking code. |
| **Structured LLM** | `src/job_radar/llm.py` | Abstract `LLMProvider` enforcing strict stdlib JSON-schema validation (`TAILORING_SELECTION_SCHEMA`), `StructuredOutputError`, controlled retry feedback, deterministic fallback when an adapter fails or no API key is configured, and fail-closed `source_id` allow-list enforcement (`validate_selected_source_ids()`, optional `allowed_source_ids` on `parse_and_validate_json()`, and `generate_tailoring_selection()`) rejecting `metrics_todo:*` and unknown IDs. |
| **Grounding Gate** | `src/job_radar/grounding.py`, `src/job_radar/grounding_rules.py` | Hard anti-hallucination gate verifying suffixed/decimal/comma metrics, contextual integers, EN/PT-BR spelled quantities & multipliers (with Unicode accent folding), scope-inflation verbs, role/seniority & decade-level experience drift, cross-company attribution (`audit_company_attribution`), cited-chunk grounding (`audit_cited_claim`), unverified entities, undeclared skills, and `metrics_todo` isolation. |
| **Artifact Compiler & HITL** | `src/job_radar/tailor.py`, `src/job_radar/dossier.py`, `src/job_radar/outreach.py`, `src/job_radar/doctor.py`, `src/job_radar/radar_vagas.py` | Emits single-column ATS-safe HTML with `data-source-id` citations, validates `selected_source_ids ⊆ retrieved_source_ids` (rejecting `metrics_todo:*`) via `validate_pack_source_ids()` before claim auditing and PDF rendering in `tailor_for_job` / `tailor_for_job_traced`, and enforces `pages == 1` via headless Chrome/Chromium. Generates interview dossiers (including contract/modality summary) and manual 3-touch outreach drafts. Exposes read-only `doctor` checks and deterministic, redacted `--json` parity across `doctor`, `scan --dry-run`, `status`, and `funnel` (`status`/`funnel` open existing SQLite DBs read-only). Zero auto-apply. |
| **Telemetry & Eval Harness** | `src/job_radar/telemetry.py`, `evals/run_evals.py`, `evals/diff_evals.py`, `evals/ablate_retrieval.py`, `evals/red_team_prompt_injection.py`, `evals/render_report_html.py`, `evals/benchmark.py`, `evals/mutate_grounding.py` | Records structured JSON spans (`retrieve`, `llm_select`, `grounding_audit`, `pdf_render` for `pipeline`; `fact_audit`, `geo_classification`, `overlap_window`, `hybrid_retrieval`, `contract_detection` for `eval`) to memory, callbacks, or JSONL via `write_spans_jsonl`, validated by `validate_spans()` / `job-radar trace --check --require-stages eval|pipeline` (schema, finite non-negative `duration_ms`, valid status, zero local-path/secret leakage, stage completeness). Runs the versioned, SHA-256-pinned evaluation suite (`v2.3.0`), compares candidates against `examples/output/eval_report_baseline.json` via `evals/diff_evals.py` (fail-closed on missing keys, F1/FPR/Recall@3/category regressions, or critical escapes), generates the offline BM25 vs Local TF-IDF Dense vs Hybrid RRF ablation matrix (`examples/output/ablation_sample.md`, `v2.3.0`: 18 queries, 9 EN→EN / 9 PT→EN — unfiltered Hybrid `MRR 0.9167`, `NDCG@3 0.9385` vs Dense `MRR 0.8889`, `NDCG@3 0.9180`; filtered `experience_bullet` `MRR 0.9444`, `NDCG@3 0.9590` across all modes), runs the 30-case offline deterministic indirect prompt-injection red-team suite (`evals/red_team_cases.json` v`1.2.0` / `examples/output/red_team_sample.md`: 30/30 blocked across EN/PT-BR JD, code-fence, HTML-comment, and Unicode/bidi claim injection, schema/fenced-JSON/nested-JSON/duplicate-key/disguised-`metrics_todo` spoofing, HTML/XSS & URL scheme/CRLF/Unicode-whitespace/`Cf` obfuscation, and secret/env exfiltration; does not measure live LLM jailbreak robustness), generates an offline self-contained HTML dashboard (zero CDN/JS, strict `html.escape`), benchmarks p50/p95 latency and estimated cost, and enforces isolated mutation testing inside `TemporaryDirectory`. |

## Offline-First vs. Optional API Adapters (Honesty Matrix)

| Capability | Default / CI Execution (100% Offline) | Optional API Adapter (Opt-In, Never Called in CI) |
| :--- | :--- | :--- |
| **Job Discovery** | `httpx.MockTransport` tests validate 200, 429, 500, timeout, invalid JSON, and unsupported providers (`inhire` stub). | Live `job-radar scan` reads public ATS JSON APIs only (no credential scraping, no CAPTCHA/anti-bot bypass). |
| **Embeddings** | `LocalTfidfEmbeddingProvider` — deterministic L2-normalized TF-IDF vectors computed locally. | `OpenAIEmbeddingProvider` (`OPENAI_API_KEY`) and `GeminiEmbeddingProvider` (`GEMINI_API_KEY`) via `httpx`. |
| **LLM Selection** | `OfflineDeterministicLLMProvider` — rule-based RRF selection conforming to `TAILORING_SELECTION_SCHEMA`. | `OpenAICompatibleLLMProvider` (`JOB_RADAR_LLM_PROVIDER=openai`) and `GeminiLLMProvider` (`JOB_RADAR_LLM_PROVIDER=gemini`). |
| **Grounding Gate** | 100% deterministic Python regex + normalization + company/citation scoping (`grounding.py`). | Same hard gate applied unchanged to any API provider output. |
| **PDF Rendering** | Mocked in CI unit tests; `pdf_render` span is marked `status=skipped` in `evals/benchmark.py`. | Optional local headless Chrome/Chromium (`CHROME_BIN`) on developer machines. |
| **Cost Estimates** | `$0.00` active offline default (`offline-deterministic`). | Reference-only per-1K-token pricing table in `telemetry.py` (`DEFAULT_PRICING_PER_1K`). |

## Quality Gates & Isolation

- **Static Checks:** `ruff check .`, `ruff format --check .`, `mypy src/job_radar` (strict mode: `disallow_untyped_defs = true`).
- **AST Hardening v3.2:** `tests/test_ast_quality.py` enforces `<= 30` LLOC/func (prod), `<= 45` LLOC/func (tests), `<= 5` params, `<= 4` nesting, and `<= 350` LLOC/module.
- **Privacy Guard:** `tests/test_pii_guard.py` scans repository text files using one-way truncated SHA-256 digests, email domain allow-lists (`example.com`/`org`/`net`), tax-ID regexes, and hardcoded local workspace path detection.
- **Test Suite Split:** `tests/` covers 123 offline tests across 16 modules, including `tests/test_retrieval.py` (Hybrid RAG, PT↔EN retrieval, grounding guards, and eval reporting), `tests/test_embedding_providers_mock.py` (injected `httpx.MockTransport` contracts for `OpenAIEmbeddingProvider` and `GeminiEmbeddingProvider`), `tests/test_llm_and_tailor.py` (structured LLM retry/fallback, secret redaction, citations, and 1-page enforcement), `tests/test_llm_providers_mock.py` (injected `httpx.MockTransport` contracts for `OpenAICompatibleLLMProvider` and `GeminiLLMProvider`), `tests/test_red_team_injection.py` (30-case red-team suite + bidi/disguised-`metrics_todo`/duplicate-JSON-key/invisible-URL regressions), `tests/test_eval_diff.py` (baseline regression diff gate), `tests/test_telemetry.py` (`validate_spans` schema/stage/duration/leak checks and `cmd_trace --check`), and `tests/test_sample_drift.py` (LF/CRLF-normalized drift guard for `ablation_sample.md`, `red_team_sample.md`, `eval_report_baseline.json`, `eval_report_sample.md`, and `eval_dashboard_sample.html`).
- **Isolated Mutation Gate:** `evals/mutate_grounding.py` copies `src/`, `evals/`, `examples/`, `tests/`, and `pyproject.toml` into a fresh `TemporaryDirectory` per mutant, sets `PYTHONPATH` to the temporary copy, never touches the working tree, and verifies `>= 90%` killed with `0` critical survivors across `grounding.py`, `grounding_rules.py` (`normalize_for_audit()`), `retrieval.py`, `filters.py`, `llm.py` (`redact_secrets()` underscore env-var prefixes and `validate_selected_source_ids()` allow-list), `doctor.py`, `tailor.py` (`validate_pack_source_ids()` allow-list and grounding hard-block), `radar_vagas.py` (`_post_alert()` redaction and uninitialized DB guard), `evals/diff_evals.py` (4 mutants: F1/FPR/critical-escape/missing-key fail-closed gates), and `telemetry.py` (5 mutants: required stages, duration validation, leakage guard, status rejection, invalid JSONL error) (54 mutants, 54/54 killed).
- **CI Gates & Triage Runbook:** GitHub Actions (`.github/workflows/ci.yml`, Python `3.11` & `3.12`) enforces `ruff`, `mypy`, `pytest -v`, `evals/run_evals.py` + `evals/diff_evals.py`, `job-radar trace --check --require-stages eval|pipeline` (`validate_spans()`), `evals/ablate_retrieval.py --check`, `evals/red_team_prompt_injection.py --check`, `evals/benchmark.py --iterations 5 --check`, and `evals/mutate_grounding.py`. See [`docs/EVAL_ONCALL_RUNBOOK.md`](EVAL_ONCALL_RUNBOOK.md) for triage steps.

## Future Publication Checklist

Before considering changing repository visibility from private to public (requires explicit human authorization):

- [ ] **Git history audit:** Confirm zero PII, tokens, local paths, or real company lists exist in any historical commit (not only `HEAD`).
- [ ] **Local-only files ignored:** Verify `profile.yaml`, `seed_companies.local.yaml`, `data/`, and any `.jsonl` traces remain gitignored and untracked.
- [ ] **PII guard green:** `pytest tests/test_pii_guard.py` passes with zero violations and neutral fictional examples (`Alex Rivera`, `Acme FinTech`, `Cobalt Payments`, `Northstar Mobile`).
- [ ] **All CI gates green on Python 3.11 & 3.12:** `ruff check .`, `ruff format --check .`, `mypy src/job_radar`, `pytest -q`, `python evals/run_evals.py`, and `python evals/mutate_grounding.py`.
- [ ] **Documentation honesty:** Keep offline defaults vs. opt-in API adapters clearly labeled; verify `LICENSE` and README claims match actual code behavior.
- [ ] **Human sign-off:** Explicit confirmation by repository owner before flipping `isPrivate`.
