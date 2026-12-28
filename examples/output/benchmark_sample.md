# Deterministic Pipeline Benchmark Sample

- **Profile:** `examples/profile.example.yaml` (fictional persona `Alex Rivera`)
- **Iterations:** 30 (cold retriever build per iteration, 100% offline)
- **PDF Render Stage:** skipped in offline harness (`status=skipped`, no headless browser invoked)

## Latency Summary (ms)

| Stage | Count | p50 (ms) | p95 (ms) | Max (ms) | Mean (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `retrieve` | 30 | 1.529 | 2.281 | 2.461 | 1.694 |
| `llm_select` | 30 | 0.029 | 0.061 | 0.083 | 0.037 |
| `grounding_audit` | 30 | 12.526 | 15.512 | 20.021 | 12.907 |
| `pdf_render` | 30 | 0.005 | 0.010 | 0.011 | 0.006 |
| `end_to_end` | 30 | 14.368 | 17.151 | 21.645 | 14.643 |

## Estimated Token & Cost Comparison (per run)

- **Estimated Input Tokens:** ~316 (heuristic: `ceil(chars / 4)`)
- **Estimated Output Tokens:** ~94 (heuristic: `ceil(chars / 4)`)

| Provider Key | Input ($/1K) | Output ($/1K) | Est. Cost / Run (USD) | Mode |
| :--- | ---: | ---: | ---: | :--- |
| `offline-deterministic` | $0.00000 | $0.00000 | $0.00000000 | Active offline default |
| `openai-compatible` | $0.00015 | $0.00060 | $0.00010380 | Configurable reference estimate |
| `gemini` | $0.00010 | $0.00040 | $0.00006920 | Configurable reference estimate |
