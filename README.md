# job-radar-hitl

Local-first, **human-in-the-loop** applied AI job discovery, hybrid RAG resume tailoring, strict anti-hallucination grounding, and deterministic evaluation harness.

> **Safety & Ethics Guarantee:** Zero auto-apply. Zero credential scraping. Zero anti-bot or CAPTCHA bypass. Every external submission, email, and LinkedIn message is reviewed and sent manually by the human operator.

![Offline deterministic evaluation dashboard showing 110 cases passing all gates](docs/assets/eval-dashboard.png)

*Screenshot of the self-contained offline evaluation dashboard ([`examples/output/eval_dashboard_sample.html`](examples/output/eval_dashboard_sample.html)) generated deterministically against the synthetic `Alex Rivera` profile (`dataset_version` `2.3.0`, zero external network calls or live APIs).*

## Offline-First vs. Optional API Adapters

This repository is engineered to be **100% deterministic, testable, and runnable offline in CI** (zero GPUs, zero paid API calls):

| Component | Default / CI Mode (100% Offline & Local) | Optional Plug-In Adapter (Requires API Key, Not Called in CI) |
| :--- | :--- | :--- |
| **Embeddings (`retrieval.py`)** | `LocalTfidfEmbeddingProvider` (deterministic L2-normalized TF-IDF vectors) | `OpenAIEmbeddingProvider` (`OPENAI_API_KEY`) · `GeminiEmbeddingProvider` (`GEMINI_API_KEY`) |
| **Lexical + Fusion (`retrieval.py`)** | Pure-Python **BM25** + Cosine Similarity + **Reciprocal Rank Fusion (RRF)** | Same hybrid fusion over plugged-in vector embeddings |
| **Structured LLM (`llm.py`)** | `OfflineDeterministicLLMProvider` (rule-based RRF selection matching JSON schema) + `validate_selected_source_ids()` / `generate_tailoring_selection()` allow-list gate | `OpenAICompatibleLLMProvider` (`JOB_RADAR_LLM_PROVIDER=openai`) · `GeminiLLMProvider` (`JOB_RADAR_LLM_PROVIDER=gemini`) |
| **Grounding Gate (`grounding.py`, `grounding_rules.py`)** | Deterministic verifier: EN/PT-BR metrics & spelled numbers, contextual integers, **scope-inflation guard**, **role/seniority & decade drift guard**, cross-company attribution, entities, skills, `metrics_todo` isolation | Same hard gate applied to any provider output |
| **Tracing & Benchmark (`telemetry.py`, `evals/benchmark.py`)** | Structured JSON spans (`retrieve`, `llm_select`, `grounding_audit`, `pdf_render`) to list/callback/JSONL + p50/p95 & token/cost estimates | Configurable reference pricing table for API adapters |
| **Evaluations & Mutation Gate (`evals/`)** | 110 fact-audit cases (EN + PT-BR + 1st-person scope-inflation + role/seniority & decade drift + positives) + geo + overlap + 18-case PT↔EN Recall@3 + **BM25 vs Dense vs Hybrid RRF ablation (`ablate_retrieval.py`)** + **30-case indirect prompt-injection red-team suite (`red_team_prompt_injection.py`)** + 8-case contract/modality (versioned + SHA-256) + offline HTML dashboard + 54-mutant isolated mutation gate (`grounding.py`, `grounding_rules.py`, `retrieval.py`, `filters.py`, `llm.py`, `doctor.py`, `tailor.py`, `radar_vagas.py`, `diff_evals.py`, `telemetry.py`) | Wave 2 roadmap: optional calibrated LLM-as-judge smoke suite |

## Architecture

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full end-to-end architecture, module contract table, offline vs. API adapter matrix, and future publication checklist. For operational CI-gate triage (eval regressions, red-team escapes, mutation survivors, and telemetry span/leakage failures), see [`docs/EVAL_ONCALL_RUNBOOK.md`](docs/EVAL_ONCALL_RUNBOOK.md).

```mermaid
flowchart LR
    A["Public ATS APIs (Greenhouse, Lever, Ashby) & Remote Boards"] --> B["fetchers.py (Typed FetchResult + MockTransport Tests)"]
    B --> C["filters.py (Geo Eligibility, Blockers, Scoring)"]
    C --> D["db.py (Local SQLite CRM + Dedup Hash)"]
    P["profile.yaml (Verified Facts Only, Gitignored)"] --> R["retrieval.py (Chunking + BM25 + Embeddings + RRF)"]
    R --> L["llm.py (Structured JSON Provider + Retry + Fallback)"]
    R --> E["tailor.py (Cited Bullet Compiler + 1-Page Gate)"]
    L --> E
    E --> H["grounding.py (Anti-Hallucination & Cross-Company Audit)"]
    H -->|"Pass + pages == 1"| I["1-Page ATS-Safe HTML / PDF"]
    H -->|"Fail"| J["Hard ValueError — Blocked"]
    P --> F["dossier.py (Interview Dossier Builder)"]
    P --> G["outreach.py (3-Touch Playbook Drafts)"]
```

## Key Capabilities

- **Hybrid RAG Retrieval (`retrieval.py`):** Chunks verified profile entries (experience bullets, production apps, featured repo, skill groups — excluding `metrics_todo`) with stable `source_id` keys (`exp:<company>:<bullet>`). Ranks candidates using **BM25 + cosine similarity + Reciprocal Rank Fusion**, returning literal evidence snippets alongside all three scores.
- **Structured LLM Adapter (`llm.py`):** Abstract `LLMProvider` with strict stdlib JSON-schema validation, `StructuredOutputError`, controlled retry feedback, deterministic offline fallback when no API key is configured, and fail-closed `source_id` allow-list enforcement (`validate_selected_source_ids()`, optional `allowed_source_ids` on `parse_and_validate_json()`, and `generate_tailoring_selection()`) rejecting `metrics_todo:*` and any ID absent from retrieved chunks.
- **Rigorous Grounding Auditor (`grounding.py` + `grounding_rules.py`):** Blocks unbacked suffixed/decimal metrics (`%`, `K+`, `M+`, `B+`, `x`), comma-separated and EN/PT-BR spelled-out numbers (`"2,500"`, `"forty engineers"`, `"five million"`, `"quarenta engenheiros"`, `"cinco milhões"`, `"três vezes"`, `"dobrou"`, `"reduziu pela metade"`), contextualized integers (`"Managed 40 engineers"`, `"Migrated 25 legacy screens"`), **scope-inflation claims** (e.g., claiming `"architected"`, `"founded"`, `"owned end-to-end"`, or `"criou do zero"` when the cited/company source only supports weaker or maintenance scope), **role/seniority & years-of-experience drift** (e.g., claiming `"VP"`, `"CTO"`, `"Principal"`, `"Staff"`, `"Director"`, `"Diretor"`, `"Líder Técnico"`, cross-company `"Senior"`, or `"over a decade"` / `"mais de uma década"` when unbacked by source text), **cross-company metric leaks** (e.g., `"10M+"` from `Acme FinTech` attributed to `Cobalt Payments`), unverified entities, undeclared skills (`Kubernetes`, `GraphQL`, `PyTorch`, `Rust`), and `metrics_todo` leaks.
- **Structured Tracing & Latency/Cost Harness (`telemetry.py` + `evals/benchmark.py`):** Emits JSON spans (`trace_id`, `span_id`, `name`, `duration_ms`, `status`, `attrs`) to memory list, callback sink, or JSONL via `write_spans_jsonl` across `retrieve`, `llm_select`, `grounding_audit`, and `pdf_render`. Supports `--trace-out` on `job-radar eval` / `job-radar tailor`, `job-radar trace <file>` summaries, and `--check --require-stages eval|pipeline` fail-closed schema/duration/leak/stage-completeness gates.
- **PT↔EN Contract & Modality Detector (`filters.py` + `dossier.py`):** Deterministically detects `CLT`, `PJ`, `B2B`, `EOR`, `REMOTE`, `HYBRID`, `ONSITE`, and timezone overlap signals (`UTC-3`, `BRAZIL_OVERLAP`, `US_OVERLAP`), exposing structured `ContractProfile` / `JobScore` metadata and surfacing contract/modality summaries in interview dossiers.
- **Real 1-Page Enforcement (`tailor.py`):** Every generated bullet carries `citations: list[str]` (`source_id` in HTML `data-source-id` and returned JSON). `_build_experiences()` and `validate_pack_source_ids()` enforce `selected_source_ids ⊆ retrieved_source_ids` (and reject `metrics_todo:*`) directly inside `tailor_for_job` and `tailor_for_job_traced` before claim auditing or PDF rendering. `tailor_for_job` raises `ValueError` if rendered PDF page count `!= 1` (unless `allow_multipage=True`).
- **Typed Discovery Reliability (`fetchers.py`):** Replaces silent exception swallowing with structured logging and typed `FetchResult` / `FetchReport` diagnostics (`rate_limited`, `http_500`, `timeout`, `invalid_json`, `unsupported_provider` stub for providers like `inhire`). Fully covered by `httpx.MockTransport` tests.
- **URL Sanitization, Key/Webhook Redaction & Read-Only Diagnostics (`filters.py` + `llm.py` + `doctor.py` + `radar_vagas.py`):** `sanitize_http_url()` restricts rendered external `apply_url` values in Markdown digests, dossiers, outreach packs, and alerts to clean `http`/`https` URLs (rejecting `javascript:`, `data:`, `file:`, CRLF/control chars, whitespace, userinfo, and Markdown link-breaking chars). `redact_secrets()` strips `?key=`/`api_key=`/`token=` query params, `key`/`api_key` key-value pairs, `Bearer` tokens, Telegram bot URL tokens (`/bot<token>/...`), and Discord webhook tokens (`/api/webhooks/<id>/<token>`) from `httpx` errors (with `from None` to avoid unredacted tracebacks) across Gemini/OpenAI adapters, `_send_alerts()` failure logs, `fetchers.py` error/log output, and `scan --dry-run` `FetchReport` diagnostics. `job-radar doctor` runs non-destructive health checks across profile/seed YAMLs, `JOB_RADAR_DATA_DIR`, SQLite schema tables (URI read-only), optional `CHROME_BIN`, and strictly redacted (`set`/`unset`) LLM/alert env vars. `job-radar doctor --json`, `job-radar scan --dry-run --json`, `job-radar status --json`, and `job-radar funnel --json` all emit deterministic (`sort_keys=True`), strictly redacted JSON with zero absolute paths (`scan --json` requires `--dry-run`, and `status`/`funnel` open existing SQLite DBs read-only without creating files when uninitialized). `job-radar scan --dry-run` prints per-source `FetchReport` counts/status with zero SQLite writes and zero alert sends.
- **Clean Company Seed Decoupling:** Personal target lists stay in gitignored `seed_companies.local.yaml`; the repo ships only fictional neutral companies in `examples/seed_companies.example.yaml`.

## Quick Start

```bash
# 60-second offline Quick Start: install, doctor, init, eval, trace, status & funnel
python -m pip install -e ".[dev]"

# Optional: copy fictional examples to private gitignored local files
cp examples/profile.example.yaml profile.yaml
cp examples/seed_companies.example.yaml seed_companies.local.yaml
export JOB_RADAR_PROFILE=profile.yaml

# Run read-only config, DB schema, and redacted env health checks (optional --json)
job-radar doctor
job-radar doctor --json

# Initialize local SQLite database using seed_companies.local.yaml (or example fallback)
job-radar init

# Run versioned offline evals and inspect structured JSONL traces
job-radar eval --json-out data/eval_report.json --trace-out data/eval_trace.jsonl
job-radar trace data/eval_trace.jsonl

# Inspect local CRM state read-only (human or deterministic redacted --json)
job-radar status
job-radar status --json
job-radar funnel
job-radar funnel --json

# Networked discovery: dry-run FetchReport diagnostics (no DB writes, no alerts) or live scan
job-radar scan --min-score 55 --dry-run
job-radar scan --min-score 55 --dry-run --json
job-radar scan --min-score 55

# Generate HITL artifacts for a selected job ID (after scan populates jobs)
job-radar tailor 1 --trace-out data/tailor_trace.jsonl
job-radar outreach 1
job-radar dossier 1
job-radar track 1 --stage APPLIED --channel ATS_DIRECT
```

## Quality Gates & Evals

Run linting, formatting, strict typing, unit/integration/security/CLI/AST tests (**123 tests**), the 110-case versioned eval suite + baseline regression diff gate, the offline retrieval ablation gate, the 30-case indirect prompt-injection red-team gate, the offline HTML dashboard, the deterministic offline benchmark gate, and the **54-mutant** isolated mutation gate:

```bash
ruff check .
ruff format --check .
mypy src/job_radar
pytest -v
python evals/run_evals.py --json-out data/eval_report.json
python evals/diff_evals.py --baseline examples/output/eval_report_baseline.json --current data/eval_report.json
python evals/ablate_retrieval.py --check
python evals/red_team_prompt_injection.py --check
python evals/render_report_html.py
python evals/benchmark.py --iterations 5 --check
python evals/mutate_grounding.py
```

| Gate | Scope | Threshold / Target |
| :--- | :--- | :--- |
| `ruff check .` | Lint (`E`, `F`, `I`, `B`, `UP`, `SIM`) on Python 3.11 & 3.12 | 0 errors |
| `ruff format --check .` | Canonical formatting check across `src/`, `tests/`, `evals/` | 0 diffs |
| `mypy src/job_radar` | Strict type-check (`disallow_untyped_defs = true`) | 0 errors |
| `tests/test_cli_smoke.py` | Offline CLI smoke tests (`init`, `status`, `funnel`, `eval`, `trace`, `outreach`, `dossier`, `track`, `tailor`, `doctor` + `--json`, `scan --dry-run` + `--json` & flag guard, `_send_alerts()` redaction), installed console entrypoint & `benchmark.py --check` | 100% pass |
| `tests/test_cli_status_funnel.py` | Offline `status --json` / `funnel --json` (uninitialized & initialized DB, secret redaction), corrupt SQLite DB regressions (`status`, `funnel`, `doctor`), and invalid seed YAML checks | 100% pass |
| `tests/test_doctor.py` | Read-only `doctor.py` edge cases (partial SQLite schema, unwritable `data_dir`/parent, non-dir/non-file paths, required-check failure formatting) | 100% pass |
| `tests/test_job_engine.py` | Filters, `sanitize_http_url()`, Markdown URL guard, scoring, outreach, dossier, SQLite CRM | 100% pass |
| `tests/test_fetchers.py` | `httpx.MockTransport` (200, 429, 500, timeout, bad JSON, unsupported ATS, error/log secret redaction) | 100% pass |
| `tests/test_retrieval.py` | Hybrid RAG, PT↔EN retrieval, API embedding key checks, scope-inflation, PT-BR spelled numbers, role/years drift, `job-radar eval` JSON/trace, offline HTML dashboard | 100% pass |
| `tests/test_llm_and_tailor.py` | Structured LLM retry/fallback/validation, `source_id` citations, cross-company audit, grounding hard-block before PDF, `pages == 1`, `redact_secrets()`, API error secret redaction | 100% pass |
| `tests/test_llm_providers_mock.py` | Pure `httpx.MockTransport` injection contracts for `OpenAICompatibleLLMProvider` & `GeminiLLMProvider` (valid JSON, retry feedback & exhaustion, HTTP 429/500 secret redaction, fail-closed `source_id` allow-list & `metrics_todo:*`, missing API key) | 100% pass |
| `tests/test_embedding_providers_mock.py` | Pure `httpx.MockTransport` injection contracts for `OpenAIEmbeddingProvider` & `GeminiEmbeddingProvider` (ordered batch embeddings, auth/query assertions, missing API key, HTTP 429/500 secret redaction with no chained cause) | 100% pass |
| `tests/test_retrieval_ablation.py` | Offline retrieval ablation metric math (Recall@1/3, MRR, NDCG@3), real `mode` switching, EN→EN/PT→EN split, determinism, `--check` floor & regression gates | 100% pass |
| `tests/test_red_team_injection.py` | Offline indirect prompt-injection red-team suite (all 4 attack classes, `--check` failure on escape), env-var secret redaction, zero-width/fullwidth/homoglyph/bidi grounding & HTML-title regressions, disguised `metrics_todo` & duplicate/nested JSON key rejections, `source_id` allow-list enforcement in `llm.py` and `tailor.py` | 100% pass |
| `tests/test_eval_diff.py` | Deterministic `diff_evals.py` regression gate tests (zero-regression pass, F1/FPR/Recall@3/category drops, critical-escape fail, missing-key/invalid-type fail-closed, deterministic JSON/Markdown with zero absolute paths, CLI smoke) | 100% pass |
| `tests/test_sample_drift.py` | Deterministic byte-for-byte (LF/CRLF-normalized) sample-drift guard for committed `examples/output/ablation_sample.md`, `examples/output/red_team_sample.md`, `examples/output/eval_report_baseline.json`, `examples/output/eval_report_sample.md`, and `examples/output/eval_dashboard_sample.html` | 100% pass |
| `tests/test_telemetry.py` | JSON spans (list/callback/JSONL), error/skipped status, p50/p95, cost estimator, schema/stage/duration/leak validation, invalid JSONL fail-closed & `cmd_trace --check` | 100% pass |
| `tests/test_pii_guard.py` | All repo text files (one-way SHA-256 digests, emails, tax ID, local paths) | 0 violations |
| `tests/test_ast_quality.py` | `src/job_radar/*.py` AST metrics | <=30 LLOC/func, <=5 params, <=4 nesting, <=350 LLOC/mod |
| `evals/run_evals.py` | 110 fact-audit cases (TP=83, FP=0, TN=27, FN=0) + geo + overlap + 18-case PT↔EN Recall@3 + 8-case contract/modality (`dataset_version` `2.3.0` + SHA-256) | `>= 104`, `F1 >= 0.90`, `FPR <= 10%`, `0` critical escapes |
| `evals/diff_evals.py` | Deterministic JSON/Markdown comparison of candidate `eval_report.json` against committed `examples/output/eval_report_baseline.json` (zero absolute paths, `sort_keys=True`, fail-closed on missing keys) | Exit `0`, no F1/FPR/Recall@3/category drops, `0` critical escapes |
| `evals/ablate_retrieval.py --check` | Offline BM25 vs Local TF-IDF Dense vs Hybrid RRF across 18 queries (9 EN→EN, 9 PT→EN): unfiltered Hybrid `R@1=0.8333`, `R@3=1.0000`, `MRR=0.9167`, `NDCG@3=0.9385` vs Dense `R@1=0.7778`, `MRR=0.8889`, `NDCG@3=0.9180`; filtered `experience_bullet` all modes `R@1=0.8889`, `R@3=1.0000`, `MRR=0.9444`, `NDCG@3=0.9590` | `Recall@3 >= 1.0`, `MRR >= 0.90`, `>=` single-mode baselines |
| `evals/red_team_prompt_injection.py --check` | 30 fictional adversarial cases across 4 classes (EN/PT-BR JD, Markdown code-fence, HTML comment, Unicode/bidi claim injection; schema/fenced-JSON/nested-JSON/duplicate-key/accented & whitespace disguised-`metrics_todo` spoofing; HTML/XSS & URL scheme/CRLF/Unicode-whitespace/`Cf` obfuscation; secret/env & `metrics_todo` exfiltration); tests deterministic offline defense layers, not live LLM jailbreak robustness | `100%` block rate, `0` critical escapes |
| `evals/render_report_html.py` | Self-contained offline HTML dashboard (zero CDN/JS, strict `html.escape`, confusion matrix + category bars) | Exit `0`, all gates pass |
| `evals/benchmark.py --iterations 5 --check` | Deterministic pipeline benchmark quality-invariant gate (no wall-clock assertions) | Exit `0`, 0 violations |
| `evals/mutate_grounding.py` | 54 isolated mutants across `grounding.py`, `grounding_rules.py`, `retrieval.py`, `filters.py`, `llm.py`, `doctor.py`, `tailor.py`, `radar_vagas.py`, `diff_evals.py`, and `telemetry.py` including F1/FPR/critical-escape/missing-key regression gates, telemetry stage/duration/status/leak/JSONL validation, Unicode normalization, underscore-prefixed env-var redaction, cloud LLM & embedding adapter HTTP secret redaction (`OpenAICompatibleLLMProvider`, `GeminiLLMProvider`, `OpenAIEmbeddingProvider`, `GeminiEmbeddingProvider`), `source_id` allow-list enforcement (`llm.py` + `tailor.py::validate_pack_source_ids`), grounding hard-block, `_post_alert()` redaction, uninitialized DB read-only guard, `sanitize_http_url()`, `redact_secrets()`, and doctor schema/permission/exit checks (**54/54 killed, 100.0%**) | `>= 90%`, `0` critical survivors |

### Sample Generated Outputs (Fictional Persona `Alex Rivera`)

- Evaluation Report: [`examples/output/eval_report_sample.md`](examples/output/eval_report_sample.md)
- Offline HTML Evaluation Dashboard (110 cases, `2.3.0`): [`examples/output/eval_dashboard_sample.html`](examples/output/eval_dashboard_sample.html)
- Benchmark Sample (5 offline iterations; `end_to_end` p50 `18.665 ms`, p95 `26.241 ms`, `pdf_render` skipped): [`examples/output/benchmark_sample.md`](examples/output/benchmark_sample.md)
- Hybrid Retrieval & Structured Selection: [`examples/output/retrieval_sample.md`](examples/output/retrieval_sample.md)
- Retrieval Ablation Matrix (BM25 vs Local TF-IDF Dense vs Hybrid RRF): [`examples/output/ablation_sample.md`](examples/output/ablation_sample.md)
- Indirect Prompt-Injection Red-Team Report (30 fictional cases, offline deterministic layers): [`examples/output/red_team_sample.md`](examples/output/red_team_sample.md)

## Configuration

| Environment Variable | Default | Purpose |
| :--- | :--- | :--- |
| `JOB_RADAR_PROFILE` | `examples/profile.example.yaml` | Path to your private verified-facts YAML profile |
| `JOB_RADAR_SEED_FILE` | `seed_companies.local.yaml` (else example) | Path to company ATS seed YAML |
| `JOB_RADAR_DATA_DIR` | `data` | Directory for local SQLite DB, digest, and generated packs |
| `JOB_RADAR_LLM_PROVIDER` | `offline` | Optional opt-in adapter: `offline`, `openai`, or `gemini` |
| `OPENAI_API_KEY` / `GEMINI_API_KEY` | Unset | Credentials for optional embedding/LLM adapters |
| `CHROME_BIN` | Auto-detected | Optional Chrome/Chromium path for headless PDF rendering |
| `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` | Unset | Optional high-fit scan alert webhook |
| `DISCORD_WEBHOOK_URL` | Unset | Optional Discord alert webhook |

## Repository Structure

```text
job-radar-hitl/
├── .github/workflows/ci.yml        # Python 3.11 & 3.12 CI: ruff + mypy + pytest + evals + bench + mutation
├── SECURITY.md                     # Threat model, controls, private-repo notice & disclosure process
├── docs/
│   ├── ARCHITECTURE.md             # End-to-end Mermaid architecture, offline vs API matrix & checklist
│   ├── EVAL_ONCALL_RUNBOOK.md      # Operational triage runbook for implemented eval, red-team, mutation & trace gates
│   └── PUBLIC_RELEASE_CHECKLIST.md # History-purge & verification checklist prior to any visibility flip
├── evals/
│   ├── ablate_retrieval.py         # Offline BM25 vs Dense vs Hybrid RRF ablation gate
│   ├── benchmark.py                # Deterministic p50/p95 latency & estimated cost harness
│   ├── cases.json                  # 110 fact-audit (EN/PT-BR/1p scope/role drift/pos) + geo + overlap + 18 PT↔EN RAG + 8 contract
│   ├── diff_evals.py               # Deterministic eval baseline comparison & regression gate
│   ├── mutate_grounding.py         # Isolated temp-copy mutation testing gate (>= 90%, 54 mutants)
│   ├── red_team_cases.json         # 30 fictional adversarial cases across 4 attack classes (EN/PT-BR)
│   ├── red_team_prompt_injection.py # Offline deterministic prompt-injection red-team gate
│   ├── render_report_html.py       # Offline, self-contained HTML eval dashboard generator
│   └── run_evals.py                # Precision/Recall/F1/FPR evaluator with CI regression gates
├── examples/
│   ├── output/
│   │   ├── ablation_sample.md      # Real sample output from ablate_retrieval.py
│   │   ├── benchmark_sample.md     # Real sample output from benchmark.py
│   │   ├── eval_dashboard_sample.html # Real offline HTML dashboard from render_report_html.py
│   │   ├── eval_report_baseline.json # Committed deterministic JSON baseline from run_evals.py
│   │   ├── eval_report_sample.md   # Real sample output from run_evals.py
│   │   ├── red_team_sample.md      # Real sample output from red_team_prompt_injection.py
│   │   └── retrieval_sample.md     # Real sample output from HybridRetriever + offline LLM
│   ├── profile.example.yaml        # Fictional persona (Alex Rivera, zero real PII)
│   └── seed_companies.example.yaml # 6 fictional companies (zero real tiers)
├── src/job_radar/
│   ├── db.py                       # SQLite persistence & funnel telemetry
│   ├── doctor.py                   # Read-only config, DB schema & redacted env health checks
│   ├── dossier.py                  # Interview preparation dossier generator
│   ├── fetchers.py                 # Public ATS pollers with typed FetchResult/FetchReport
│   ├── filters.py                  # Deterministic geo, blocker, URL sanitization & fit scoring
│   ├── grounding.py                # Anti-hallucination, scope & cross-company auditor
│   ├── grounding_rules.py          # EN/PT-BR regexes, scope patterns & vocab helpers
│   ├── llm.py                      # Structured LLMProvider interface + retry + offline fallback
│   ├── outreach.py                 # Manual 3-touch outreach playbook builder
│   ├── radar_vagas.py              # CLI entrypoint (`job-radar`)
│   ├── retrieval.py                # Chunking + BM25 + pluggable embeddings + RRF
│   ├── schema.sql                  # Relational CRM schema
│   ├── tailor.py                   # Cited HTML/PDF compiler & 1-page enforcer
│   └── telemetry.py                # Structured JSON span tracer & cost/latency estimators
└── tests/
    ├── test_ast_quality.py         # AST Code Hardening v3.2 gate
    ├── test_cli_smoke.py           # Offline CLI smoke, doctor & benchmark --check gate tests
    ├── test_cli_status_funnel.py   # Offline status/funnel --json & corrupt-DB regression tests
    ├── test_doctor.py              # Read-only doctor edge-case unit tests (schema, permissions)
    ├── test_embedding_providers_mock.py # Injected MockTransport contracts for OpenAI & Gemini embeddings
    ├── test_eval_diff.py           # Deterministic eval baseline diff & regression gate tests
    ├── test_fetchers.py            # MockTransport HTTP reliability & error tests
    ├── test_job_engine.py          # Core engine, URL sanitizer & CRM unit tests
    ├── test_llm_and_tailor.py      # Structured LLM retry, redaction, citations & 1-page gate tests
    ├── test_llm_providers_mock.py  # Injected MockTransport contracts for OpenAI & Gemini adapters
    ├── test_pii_guard.py           # One-way SHA-256 PII & path scanner
    ├── test_red_team_injection.py  # Offline prompt-injection red-team & regression tests
    ├── test_retrieval.py           # Hybrid RAG, PT↔EN, scope, PT-BR, drift & eval dashboard tests
    ├── test_retrieval_ablation.py  # Ablation metric math, mode switching & gate tests
    ├── test_sample_drift.py        # Committed sample-output drift guard (LF/CRLF-normalized)
    └── test_telemetry.py           # Tracing, percentile & token/cost unit tests
```

## License

MIT — see [LICENSE](LICENSE).
