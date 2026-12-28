# Retrieval Ablation Matrix (Offline Deterministic)

- **Dataset:** `evals/cases.json` v`2.2.0` (`a3d90a114b02…`) — **9 queries** (4 EN→EN, 5 PT→EN cross-lingual)
- **Profile:** `examples/profile.example.yaml` (fictional persona `Alex Rivera`, 14 total chunks / 6 `experience_bullet` chunks)
- **Ranking Engine:** Real `HybridRetriever.retrieve(mode=...)` in `src/job_radar/retrieval.py` (`RRF_K = 60`, shared `expand_cross_lingual_query()`)

> **Offline Embedder Disclaimer:** Dense/Vector-only mode runs with `LocalTfidfEmbeddingProvider` (deterministic L2-normalized local TF-IDF vectors computed offline in Python). It does **not** call a live neural embedding API (such as Gemini or OpenAI embeddings). Production API adapters remain optional and opt-in.

## Unfiltered Corpus (`kind_filter=None`, 14 chunks)

| Mode | Slice | n | Recall@1 | Recall@3 | MRR | NDCG@3 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| BM25-only (lexical) | Overall | 9 | 0.8889 | 1.0000 | 0.9444 | 0.9590 |
| BM25-only (lexical) | EN→EN | 4 | 0.7500 | 1.0000 | 0.8750 | 0.9077 |
| BM25-only (lexical) | PT→EN | 5 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Dense/Vector-only (Local TF-IDF) | Overall | 9 | 0.7778 | 1.0000 | 0.8889 | 0.9180 |
| Dense/Vector-only (Local TF-IDF) | EN→EN | 4 | 0.7500 | 1.0000 | 0.8750 | 0.9077 |
| Dense/Vector-only (Local TF-IDF) | PT→EN | 5 | 0.8000 | 1.0000 | 0.9000 | 0.9262 |
| Hybrid RRF (`BM25 + Dense`) | Overall | 9 | 0.8889 | 1.0000 | 0.9444 | 0.9590 |
| Hybrid RRF (`BM25 + Dense`) | EN→EN | 4 | 0.7500 | 1.0000 | 0.8750 | 0.9077 |
| Hybrid RRF (`BM25 + Dense`) | PT→EN | 5 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

## Production Filtered Scope (`kind_filter='experience_bullet'`, 6 chunks)

| Mode | Slice | n | Recall@1 | Recall@3 | MRR | NDCG@3 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| BM25-only (lexical) | Overall | 9 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| BM25-only (lexical) | EN→EN | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| BM25-only (lexical) | PT→EN | 5 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Dense/Vector-only (Local TF-IDF) | Overall | 9 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Dense/Vector-only (Local TF-IDF) | EN→EN | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Dense/Vector-only (Local TF-IDF) | PT→EN | 5 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Hybrid RRF (`BM25 + Dense`) | Overall | 9 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Hybrid RRF (`BM25 + Dense`) | EN→EN | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Hybrid RRF (`BM25 + Dense`) | PT→EN | 5 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

## Key Takeaways

- **Why unfiltered evaluation matters:** On the 6-chunk `experience_bullet` scope used in `run_evals.py`, all three modes tie at `1.0000` across Recall@1/3, MRR, and NDCG@3 because each bullet has distinct keywords.
- **Where Hybrid RRF wins over Dense-only:** On the unfiltered 14-chunk corpus (including competing `skill_group` and `project` chunks), PT→EN query `concorrencia Jetpack Compose checkout StateFlow` ranks `skill:android_core` above the target bullet under TF-IDF cosine (`#2`), while BM25 ranks the target bullet `#1` — RRF fusion breaks the tie in favor of the target (`MRR 0.9444` vs `0.8889`, `NDCG@3 0.9590` vs `0.9180`).
- **Why `kind_filter='experience_bullet'` is enforced in tailoring:** Unfiltered EN→EN query `Android Keystore certificate pinning R8 ProGuard security` ranks `skill:security` `#1` across all modes, pushing `exp:cobalt_payments:cobalt_security` to `#2` — confirming why resume bullet retrieval filters by chunk kind.
