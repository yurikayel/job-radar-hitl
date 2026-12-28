# Hybrid Retrieval Sample (Alex Rivera — Fictional Profile)

> Generated offline with `BM25` + `LocalTfidfEmbeddingProvider` + Reciprocal Rank Fusion (`k=60`). Zero network or paid API calls.

**Query:** Senior Android Engineer building modular Kotlin payment SDKs, Jetpack Compose checkout flows with StateFlow, offline-first Room wallets, and Keystore security.

| Rank | `source_id` | Company | BM25 | Cosine | Hybrid (RRF) | Literal Evidence Snippet |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 1 | `exp:acme_fintech:acme_sdk_mod` | Acme FinTech | 10.9115 | 0.3688 | 0.032258 | Architected modular Kotlin SDKs integrated into consumer payment apps serving 10M+ downloads with stable public interfaces and automated CI checks. |
| 2 | `exp:acme_fintech:acme_compose_state` | Acme FinTech | 8.4042 | 0.2943 | 0.031746 | Built checkout and ledger screens in Jetpack Compose backed by unidirectional StateFlow pipelines and JUnit test suites. |
| 3 | `exp:cobalt_payments:cobalt_security` | Cobalt Payments | 7.9570 | 0.2684 | 0.031250 | Implemented mobile payment security controls including Android Keystore token storage, certificate pinning, and R8/ProGuard hardening. |
| 4 | `exp:cobalt_payments:cobalt_testing` | Cobalt Payments | 4.6878 | 0.1577 | 0.030303 | Maintained high-reliability REST synchronization modules and SQLite caches supporting card-present checkout flows. |
| 5 | `exp:northstar_mobile:northstar_wallet` | Northstar Mobile | 4.4026 | 0.1501 | 0.029631 | Delivered offline-first mobile wallet features using Room local persistence and Clean Architecture for regional retail partners (500K+ downloads). |

## Structured Selection Output (`OfflineDeterministicLLMProvider`)

```json
{
  "angle": "fintech_payments",
  "selected_source_ids": [
    "exp:acme_fintech:acme_sdk_mod",
    "exp:acme_fintech:acme_compose_state",
    "exp:cobalt_payments:cobalt_security",
    "exp:cobalt_payments:cobalt_testing",
    "exp:northstar_mobile:northstar_wallet"
  ],
  "rationale": "Offline deterministic selection of 5 RRF-ranked verified chunks."
}
```
