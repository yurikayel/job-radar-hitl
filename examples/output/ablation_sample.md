# Retrieval Ablation Matrix (Offline Deterministic)

- **Dataset:** `evals/cases.json` v`2.3.0` (`8c7dd11c47bd…`) — **18 queries** (9 EN→EN, 9 PT→EN cross-lingual)
- **Profile:** `examples/profile.example.yaml` (fictional persona `Alex Rivera`, 14 total chunks / 6 `experience_bullet` chunks)
- **Ranking Engine:** Real `HybridRetriever.retrieve(mode=...)` in `src/job_radar/retrieval.py` (`RRF_K = 60`, shared `expand_cross_lingual_query()`)

> **Offline Embedder Disclaimer:** Dense/Vector-only mode runs with `LocalTfidfEmbeddingProvider` (deterministic L2-normalized local TF-IDF vectors computed offline in Python). It does **not** call a live neural embedding API (such as Gemini or OpenAI embeddings). Production API adapters remain optional and opt-in.

## Unfiltered Corpus (`kind_filter=None`, 14 chunks)

| Mode | Slice | n | Recall@1 | Recall@3 | MRR | NDCG@3 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| BM25-only (lexical) | Overall | 18 | 0.8333 | 1.0000 | 0.9167 | 0.9385 |
| BM25-only (lexical) | EN→EN | 9 | 0.8889 | 1.0000 | 0.9444 | 0.9590 |
| BM25-only (lexical) | PT→EN | 9 | 0.7778 | 1.0000 | 0.8889 | 0.9180 |
| Dense/Vector-only (Local TF-IDF) | Overall | 18 | 0.7778 | 1.0000 | 0.8889 | 0.9180 |
| Dense/Vector-only (Local TF-IDF) | EN→EN | 9 | 0.8889 | 1.0000 | 0.9444 | 0.9590 |
| Dense/Vector-only (Local TF-IDF) | PT→EN | 9 | 0.6667 | 1.0000 | 0.8333 | 0.8770 |
| Hybrid RRF (`BM25 + Dense`) | Overall | 18 | 0.8333 | 1.0000 | 0.9167 | 0.9385 |
| Hybrid RRF (`BM25 + Dense`) | EN→EN | 9 | 0.8889 | 1.0000 | 0.9444 | 0.9590 |
| Hybrid RRF (`BM25 + Dense`) | PT→EN | 9 | 0.7778 | 1.0000 | 0.8889 | 0.9180 |

## Production Filtered Scope (`kind_filter='experience_bullet'`, 6 chunks)

| Mode | Slice | n | Recall@1 | Recall@3 | MRR | NDCG@3 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| BM25-only (lexical) | Overall | 18 | 0.8889 | 1.0000 | 0.9444 | 0.9590 |
| BM25-only (lexical) | EN→EN | 9 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| BM25-only (lexical) | PT→EN | 9 | 0.7778 | 1.0000 | 0.8889 | 0.9180 |
| Dense/Vector-only (Local TF-IDF) | Overall | 18 | 0.8889 | 1.0000 | 0.9444 | 0.9590 |
| Dense/Vector-only (Local TF-IDF) | EN→EN | 9 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Dense/Vector-only (Local TF-IDF) | PT→EN | 9 | 0.7778 | 1.0000 | 0.8889 | 0.9180 |
| Hybrid RRF (`BM25 + Dense`) | Overall | 18 | 0.8889 | 1.0000 | 0.9444 | 0.9590 |
| Hybrid RRF (`BM25 + Dense`) | EN→EN | 9 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Hybrid RRF (`BM25 + Dense`) | PT→EN | 9 | 0.7778 | 1.0000 | 0.8889 | 0.9180 |

## Key Takeaways

- **Production filtered scope (`6` `experience_bullet` chunks):** All three modes tie at `Recall@1 0.8889`, `Recall@3 1.0000`, `MRR 0.9444`, `NDCG@3 0.9590` — the harder PT→EN synonym queries (`telas de pagamento e extrato fluxo unidirecional` and `testes de interface automatizados em times remotos multiplataforma`) land at `#2` because terms such as `extrato`, `unidirecional`, `remotos`, and `multiplataforma` are outside `CROSS_LINGUAL_SYNONYMS`.
- **Where Hybrid RRF wins over Dense-only:** On the unfiltered 14-chunk corpus (including competing `skill_group` and `project` chunks), PT→EN query `concorrencia Jetpack Compose checkout StateFlow` ranks `skill:android_core` above the target bullet under TF-IDF cosine (`#2`), while BM25 ranks the target bullet `#1` — RRF fusion breaks the tie in favor of the target (`MRR 0.9167` vs `0.8889`, `NDCG@3 0.9385` vs `0.9180`).
- **Why `kind_filter='experience_bullet'` is enforced in tailoring:** Unfiltered EN→EN query `Android Keystore certificate pinning R8 ProGuard security` ranks `skill:security` `#1` across all modes, pushing `exp:cobalt_payments:cobalt_security` to `#2` — confirming why resume bullet retrieval filters by chunk kind.
