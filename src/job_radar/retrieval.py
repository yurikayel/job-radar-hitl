"""Hybrid RAG retrieval combining BM25, pluggable embeddings, and Reciprocal Rank Fusion."""

from __future__ import annotations

import math
import os
import re
import unicodedata
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import httpx

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[+/._#-][a-z0-9]+)*\+?", re.IGNORECASE)
RRF_K = 60
BM25_K1 = 1.5
BM25_B = 0.75

CROSS_LINGUAL_PHRASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("banco de dados", ("database", "sqlite", "sql")),
    ("offline first", ("offline-first", "offline", "local", "persistence", "persistencia")),
    ("testes unitarios", ("junit", "unit", "tests")),
)
CROSS_LINGUAL_SYNONYMS: dict[str, tuple[str, ...]] = {
    "pagamento": ("payment", "payments"),
    "pagamentos": ("payment", "payments"),
    "payment": ("pagamento", "pagamentos"),
    "payments": ("pagamento", "pagamentos"),
    "database": ("sql", "sqlite", "banco"),
    "carteira": ("wallet", "wallets"),
    "carteiras": ("wallet", "wallets"),
    "wallet": ("carteira", "carteiras"),
    "wallets": ("carteira", "carteiras"),
    "offline-first": ("offline", "local", "persistence", "persistencia"),
    "offline": ("offline-first", "local", "persistence", "persistencia"),
    "concorrencia": ("concurrency", "coroutines", "stateflow"),
    "concurrency": ("concorrencia", "coroutines", "stateflow"),
    "seguranca": ("security",),
    "security": ("seguranca",),
    "sincronizacao": ("synchronization", "sync"),
    "synchronization": ("sincronizacao", "sync"),
    "teste": ("test", "tests"),
    "testes": ("test", "tests"),
    "tests": ("teste", "testes"),
    "arquitetura": ("architecture",),
    "architecture": ("arquitetura",),
    "modulo": ("module", "modules"),
    "modulos": ("module", "modules"),
    "modules": ("modulo", "modulos"),
    "tela": ("screen", "screens"),
    "telas": ("screen", "screens"),
    "screens": ("tela", "telas"),
}


@dataclass(frozen=True)
class Chunk:
    """Indexed career evidence chunk anchored by a stable source_id."""

    source_id: str
    kind: str
    company: str
    text: str
    skills: tuple[str, ...] = field(default_factory=tuple)
    period: str = ""


@dataclass(frozen=True)
class EvidenceItem:
    """Retrieved evidence chunk with BM25, vector, and RRF hybrid scores."""

    source_id: str
    kind: str
    company: str
    text: str
    bm25_score: float
    vector_score: float
    hybrid_score: float
    bm25_rank: int
    vector_rank: int


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def tokenize(text: str) -> list[str]:
    """Normalize text and extract lowercase technical/numeric tokens."""
    return [tok.lower() for tok in TOKEN_RE.findall(_strip_accents(text))]


def expand_cross_lingual_query(query: str) -> str:
    """Append lightweight PT<->EN technical synonyms without altering original query tokens."""
    tokens = tokenize(query)
    seen = set(tokens)
    extra: list[str] = []
    folded = _strip_accents(query).lower()
    for phrase, targets in CROSS_LINGUAL_PHRASES:
        if phrase in folded:
            extra.extend(t for t in targets if t not in seen)
            seen.update(targets)
    for tok in tokens:
        targets = CROSS_LINGUAL_SYNONYMS.get(tok, ())
        extra.extend(t for t in targets if t not in seen)
        seen.update(targets)
    return f"{query} {' '.join(extra)}" if extra else query


def _slug_part(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return cleaned or "item"


def _experience_chunks(profile: dict[str, Any], lang: str) -> list[Chunk]:
    text_key = "text_pt" if lang == "pt" else "text_en"
    chunks: list[Chunk] = []
    for exp in profile.get("experiences", []):
        exp_id = _slug_part(exp.get("id") or exp.get("company") or "exp")
        company = str(exp.get("company", ""))
        period = str(exp.get("period", ""))
        for bullet in exp.get("bullets", []):
            bullet_id = _slug_part(bullet.get("id") or "bullet")
            text = str(bullet.get(text_key) or bullet.get("text_en") or "")
            skills = tuple(str(s) for s in bullet.get("skills", []))
            chunks.append(Chunk(f"exp:{exp_id}:{bullet_id}", "experience_bullet", company, text, skills, period))
    return chunks


def _project_chunks(profile: dict[str, Any], lang: str) -> list[Chunk]:
    projects = profile.get("projects", {})
    chunks: list[Chunk] = []
    for app in projects.get("production_apps", []):
        name = str(app.get("name", "app"))
        downloads = str(app.get("verified_downloads", ""))
        chunks.append(Chunk(f"project:app:{_slug_part(name)}", "project", name, f"{name} ({downloads})"))
    featured = projects.get("featured_repo")
    if isinstance(featured, dict):
        name = str(featured.get("name", "featured"))
        summary = str(featured.get("summary_pt" if lang == "pt" else "summary_en") or featured.get("summary_en", ""))
        chunks.append(Chunk(f"project:featured:{_slug_part(name)}", "project", name, f"{name}: {summary}"))
    return chunks


def _skill_chunks(profile: dict[str, Any]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for group, items in profile.get("skills", {}).items():
        if not isinstance(items, list):
            continue
        skills = tuple(str(item) for item in items)
        text = f"{group.replace('_', ' ')}: {', '.join(skills)}"
        chunks.append(Chunk(f"skill:{_slug_part(group)}", "skill_group", "", text, skills))
    return chunks


def chunk_profile(profile: dict[str, Any], lang: str = "en") -> list[Chunk]:
    """Build deterministic evidence chunks from verified profile sections (excludes metrics_todo)."""
    return [
        *_experience_chunks(profile, lang),
        *_project_chunks(profile, lang),
        *_skill_chunks(profile),
    ]


class EmbeddingProvider(ABC):
    """Pluggable vector embedding provider interface."""

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Encode texts into dense float vectors."""


def _l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return vector
    return [v / norm for v in vector]


class LocalTfidfEmbeddingProvider(EmbeddingProvider):
    """Deterministic offline TF-IDF embedding provider requiring zero API keys or GPUs."""

    def __init__(self, corpus: list[str] | None = None) -> None:
        self._vocab: dict[str, int] = {}
        self._idf: dict[str, float] = {}
        if corpus:
            self.fit(corpus)

    def fit(self, corpus: list[str]) -> None:
        """Build deterministic vocabulary and smoothed IDF table from corpus."""
        n_docs = len(corpus)
        df: Counter[str] = Counter()
        for doc in corpus:
            for term in set(tokenize(doc)):
                df[term] += 1
        sorted_terms = sorted(df.keys())
        self._vocab = {term: idx for idx, term in enumerate(sorted_terms)}
        self._idf = {term: math.log((n_docs + 1) / (df[term] + 1)) + 1.0 for term in sorted_terms}

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return L2-normalized TF-IDF vectors for each input text."""
        if not self._vocab and texts:
            self.fit(texts)
        dim = len(self._vocab)
        vectors: list[list[float]] = []
        for text in texts:
            counts = Counter(tokenize(text))
            vec = [0.0] * dim
            for term, freq in counts.items():
                idx = self._vocab.get(term)
                if idx is not None:
                    vec[idx] = (1.0 + math.log(freq)) * self._idf[term]
            vectors.append(_l2_normalize(vec))
        return vectors


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """Optional OpenAI embeddings adapter via httpx (not invoked in CI)."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "text-embedding-3-small",
        timeout: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.model = model
        self.timeout = timeout
        self._transport = transport

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Call OpenAI /v1/embeddings endpoint and return embedding vectors."""
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required for OpenAIEmbeddingProvider.")
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {"model": self.model, "input": texts}
        try:
            with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
                resp = client.post("https://api.openai.com/v1/embeddings", headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json().get("data", [])
        except httpx.HTTPError as exc:
            from .llm import redact_secrets

            raise httpx.HTTPError(redact_secrets(str(exc))) from None
        return [item["embedding"] for item in sorted(data, key=lambda x: x["index"])]


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Optional Gemini embeddings adapter via httpx (not invoked in CI)."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "text-embedding-004",
        timeout: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")
        self.model = model
        self.timeout = timeout
        self._transport = transport

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Call Gemini batchEmbedContents endpoint and return embedding vectors."""
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is required for GeminiEmbeddingProvider.")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:batchEmbedContents"
        requests = [{"model": f"models/{self.model}", "content": {"parts": [{"text": t}]}} for t in texts]
        try:
            with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
                resp = client.post(url, params={"key": self.api_key}, json={"requests": requests})
                resp.raise_for_status()
                embeddings = resp.json().get("embeddings", [])
        except httpx.HTTPError as exc:
            from .llm import redact_secrets

            raise httpx.HTTPError(redact_secrets(str(exc))) from None
        return [item["values"] for item in embeddings]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    mag_a = math.sqrt(sum(a * a for a in vec_a))
    mag_b = math.sqrt(sum(b * b for b in vec_b))
    if mag_a == 0.0 or mag_b == 0.0:
        return 0.0
    return dot / (mag_a * mag_b)


class BM25Index:
    """Pure-Python BM25 lexical index."""

    def __init__(self, documents: list[str]) -> None:
        self._tokenized = [tokenize(doc) for doc in documents]
        self._n_docs = len(self._tokenized)
        self._doc_lens = [len(tokens) for tokens in self._tokenized]
        self._avg_len = sum(self._doc_lens) / self._n_docs if self._n_docs else 1.0
        self._term_freqs = [Counter(tokens) for tokens in self._tokenized]
        self._df: Counter[str] = Counter()
        for tf in self._term_freqs:
            for term in tf:
                self._df[term] += 1

    def score_all(self, query: str) -> list[float]:
        """Score every indexed document against query tokens using BM25."""
        q_terms = tokenize(query)
        scores = [0.0] * self._n_docs
        for term in q_terms:
            df = self._df.get(term, 0)
            if df == 0:
                continue
            idf = math.log(((self._n_docs - df + 0.5) / (df + 0.5)) + 1.0)
            for idx, tf_map in enumerate(self._term_freqs):
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                denom = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * (self._doc_lens[idx] / self._avg_len))
                scores[idx] += idf * (tf * (BM25_K1 + 1.0)) / denom
        return scores


def _rank_indices(scores: list[float]) -> dict[int, int]:
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return {doc_idx: rank for rank, doc_idx in enumerate(order, 1)}


def _chunk_search_text(chunk: Chunk) -> str:
    extra = " ".join(chunk.skills)
    return f"{chunk.company} {extra} {chunk.text}".strip()


def _sort_evidence_items(items: list[EvidenceItem], mode: str) -> None:
    if mode == "hybrid":
        items.sort(key=lambda item: (-item.hybrid_score, -item.bm25_score, item.source_id))
    elif mode == "bm25":
        items.sort(key=lambda item: (-item.bm25_score, item.bm25_rank, item.source_id))
    elif mode in ("dense", "vector"):
        items.sort(key=lambda item: (-item.vector_score, item.vector_rank, item.source_id))
    else:
        raise ValueError(f"Unsupported retrieval mode {mode!r}; expected 'bm25', 'dense'/'vector', or 'hybrid'.")


class HybridRetriever:
    """Hybrid retriever fusing BM25 lexical and embedding cosine scores via RRF."""

    def __init__(self, chunks: list[Chunk], embedding_provider: EmbeddingProvider | None = None) -> None:
        self.chunks = list(chunks)
        corpus = [_chunk_search_text(c) for c in self.chunks]
        self.embedding_provider = embedding_provider or LocalTfidfEmbeddingProvider(corpus)
        self._bm25 = BM25Index(corpus)
        self._vectors = self.embedding_provider.embed_texts(corpus) if corpus else []

    @classmethod
    def from_profile(
        cls,
        profile: dict[str, Any],
        lang: str = "en",
        embedding_provider: EmbeddingProvider | None = None,
    ) -> HybridRetriever:
        """Construct a retriever directly from a verified profile YAML dict."""
        return cls(chunk_profile(profile, lang=lang), embedding_provider=embedding_provider)

    def retrieve(
        self,
        query: str,
        top_k: int = 6,
        kind_filter: str | None = None,
        mode: str = "hybrid",
    ) -> list[EvidenceItem]:
        """Retrieve top_k grounded chunks ranked by hybrid RRF, BM25-only, or dense cosine."""
        if not self.chunks or top_k <= 0:
            return []
        expanded_query = expand_cross_lingual_query(query)
        bm25_scores = self._bm25.score_all(expanded_query)
        q_vec = self.embedding_provider.embed_texts([expanded_query])[0]
        vec_scores = [cosine_similarity(q_vec, doc_vec) for doc_vec in self._vectors]
        bm25_ranks = _rank_indices(bm25_scores)
        vec_ranks = _rank_indices(vec_scores)
        items: list[EvidenceItem] = []
        for idx, chunk in enumerate(self.chunks):
            if kind_filter and chunk.kind != kind_filter:
                continue
            b_rank, v_rank = bm25_ranks[idx], vec_ranks[idx]
            rrf = (1.0 / (RRF_K + b_rank)) + (1.0 / (RRF_K + v_rank))
            items.append(
                EvidenceItem(
                    source_id=chunk.source_id,
                    kind=chunk.kind,
                    company=chunk.company,
                    text=chunk.text,
                    bm25_score=round(bm25_scores[idx], 4),
                    vector_score=round(vec_scores[idx], 4),
                    hybrid_score=round(rrf, 6),
                    bm25_rank=b_rank,
                    vector_rank=v_rank,
                )
            )
        _sort_evidence_items(items, mode)
        return items[:top_k]
