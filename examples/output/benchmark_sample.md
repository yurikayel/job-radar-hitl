# Deterministic Pipeline Benchmark Sample

- **Profile:** `examples/profile.example.yaml` (fictional persona `Alex Rivera`)
- **Iterations:** 5 (cold retriever build per iteration, 100% offline)
- **LLM Select Stage:** runs `generate_tailoring_selection()` with `source_id` allow-list enforcement against `OfflineDeterministicLLMProvider` (offline, zero live API calls)
- **PDF Render Stage:** skipped in offline harness (`status=skipped`, no headless browser invoked)

## Latency Summary (ms)

| Stage | Count | p50 (ms) | p95 (ms) | Max (ms) | Mean (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `retrieve` | 5 | 1.425 | 1.943 | 2.054 | 1.564 |
| `llm_select` | 5 | 0.033 | 0.070 | 0.074 | 0.045 |
| `grounding_audit` | 5 | 17.106 | 24.241 | 25.865 | 18.935 |
| `pdf_render` | 5 | 0.005 | 0.005 | 0.006 | 0.005 |
| `end_to_end` | 5 | 18.665 | 26.241 | 28.000 | 20.548 |

## Estimated Token & Cost Comparison (per run)

- **Estimated Input Tokens:** ~316 (heuristic: `ceil(chars / 4)`)
- **Estimated Output Tokens:** ~94 (heuristic: `ceil(chars / 4)`)

| Provider Key | Input ($/1K) | Output ($/1K) | Est. Cost / Run (USD) | Mode |
| :--- | ---: | ---: | ---: | :--- |
| `offline-deterministic` | $0.00000 | $0.00000 | $0.00000000 | Active offline default |
| `openai-compatible` | $0.00015 | $0.00060 | $0.00010380 | Configurable reference estimate |
| `gemini` | $0.00010 | $0.00040 | $0.00006920 | Configurable reference estimate |
