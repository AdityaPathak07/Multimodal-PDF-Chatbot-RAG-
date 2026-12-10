"""Hybrid retrieval combining Pinecone dense vectors and BM25 via RRF."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document

CACHE_DIR = Path("chunk_cache")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do", "does",
    "for", "from", "had", "has", "have", "how", "in", "into", "is", "it", "its",
    "of", "on", "or", "that", "the", "their", "them", "there", "these", "they",
    "this", "to", "was", "were", "what", "when", "where", "which", "who", "why",
    "will", "with",
})


def tokenize(text: str, remove_stopwords: bool = False) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25 lexical matching."""
    tokens = _TOKEN_RE.findall(text.lower())
    if not remove_stopwords:
        return tokens
    filtered = [t for t in tokens if t not in _STOPWORDS]
    return filtered or tokens


class BM25Okapi:
    """Lightweight Okapi BM25 ranker over in-memory chunk texts."""

    def __init__(self, corpus: Iterable[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.tokenized_docs = [tokenize(text, remove_stopwords=True) for text in corpus]
        self.corpus_size = len(self.tokenized_docs)
        self.doc_freqs: list[Counter[str]] = [Counter(tokens) for tokens in self.tokenized_docs]
        self.doc_lens = [len(tokens) for tokens in self.tokenized_docs]
        self.avgdl = (sum(self.doc_lens) / self.corpus_size) if self.corpus_size else 0.0

        df: Counter[str] = Counter()
        for counts in self.doc_freqs:
            df.update(counts.keys())

        self.idf = {
            term: math.log((self.corpus_size - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def get_scores(self, query: str) -> list[float]:
        """Compute BM25 relevance scores for each document in the corpus."""
        if not self.corpus_size or self.avgdl == 0:
            return [0.0] * self.corpus_size

        query_tokens = tokenize(query, remove_stopwords=True)
        scores = [0.0] * self.corpus_size
        for term in query_tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx, counts in enumerate(self.doc_freqs):
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * (self.doc_lens[idx] / self.avgdl))
                scores[idx] += idf * ((tf * (self.k1 + 1.0)) / denom)
        return scores


def _record_to_document(vid: str, metadata: dict) -> tuple[str, Document]:
    meta = dict(metadata)
    text = meta.pop("text", "")
    return vid, Document(page_content=text, metadata=meta)


def save_namespace_chunks(
    namespace: str,
    docs: list[Document],
    ids: list[str] | None = None,
    cache_dir: Path = CACHE_DIR,
) -> None:
    """Persist chunk texts and metadata locally so BM25 can index the namespace."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for idx, doc in enumerate(docs):
        vid = ids[idx] if ids and idx < len(ids) else f"{namespace}-{idx}"
        records.append({"id": vid, "text": doc.page_content, "metadata": doc.metadata})
    (cache_dir / f"{namespace}.json").write_text(
        json.dumps(records, ensure_ascii=False), encoding="utf-8"
    )


def load_namespace_chunks(
    index,
    namespace: str,
    cache_dir: Path = CACHE_DIR,
) -> list[tuple[str, Document]]:
    """Load chunks for a namespace from cache, hydrating from Pinecone if absent."""
    cache_path = cache_dir / f"{namespace}.json"
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        return [(r["id"], Document(page_content=r["text"], metadata=r["metadata"])) for r in raw]

    vector_ids: list[str] = []
    for id_batch in index.list(namespace=namespace):
        vector_ids.extend(id_batch)

    records: list[dict] = []
    for start in range(0, len(vector_ids), 50):
        resp = index.fetch(ids=vector_ids[start : start + 50], namespace=namespace)
        for vid, vec in resp.vectors.items():
            meta = dict(vec.metadata or {})
            text = meta.pop("text", "")
            records.append({"id": vid, "text": text, "metadata": meta})

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    return [(r["id"], Document(page_content=r["text"], metadata=r["metadata"])) for r in records]


def _query_dense(
    index,
    embeddings,
    namespace: str,
    query: str,
    top_k: int,
) -> list[tuple[str, float, Document]]:
    query_vec = embeddings.embed_query(query)
    resp = index.query(
        namespace=namespace,
        vector=query_vec,
        top_k=top_k,
        include_metadata=True,
    )
    results = []
    for match in resp.matches:
        vid, doc = _record_to_document(match.id, match.metadata or {})
        results.append((vid, float(match.score), doc))
    return results


def retrieve_dense(
    index,
    embeddings,
    namespace: str,
    query: str,
    k: int = 5,
) -> list[Document]:
    """Retrieve top-k chunks using Pinecone dense cosine similarity."""
    return [doc for _, _, doc in _query_dense(index, embeddings, namespace, query, top_k=k)]


def retrieve_hybrid(
    index,
    embeddings,
    namespace: str,
    query: str,
    k: int = 5,
    candidate_k: int = 20,
    dense_weight: float = 0.5,
    sparse_weight: float = 0.5,
    rrf_k: int = 60,
    cache_dir: Path = CACHE_DIR,
) -> list[Document]:
    """Retrieve top-k chunks fusing Pinecone dense search and BM25 via RRF."""
    pool_k = max(candidate_k, k)
    dense_hits = _query_dense(index, embeddings, namespace, query, top_k=pool_k)

    chunks = load_namespace_chunks(index, namespace, cache_dir=cache_dir)
    if not chunks:
        return [doc for _, _, doc in dense_hits[:k]]

    bm25 = BM25Okapi(doc.page_content for _, doc in chunks)
    bm25_scores = bm25.get_scores(query)
    sparse_ranked = sorted(
        ((idx, score) for idx, score in enumerate(bm25_scores) if score > 0.0),
        key=lambda item: item[1],
        reverse=True,
    )[:pool_k]

    doc_map: dict[str, Document] = {}
    rrf_scores: dict[str, float] = {}

    for rank, (vid, _, doc) in enumerate(dense_hits, start=1):
        doc_map[vid] = doc
        rrf_scores[vid] = rrf_scores.get(vid, 0.0) + dense_weight / (rrf_k + rank)

    for rank, (idx, _) in enumerate(sparse_ranked, start=1):
        vid, doc = chunks[idx]
        doc_map[vid] = doc
        rrf_scores[vid] = rrf_scores.get(vid, 0.0) + sparse_weight / (rrf_k + rank)

    ranked_ids = sorted(rrf_scores, key=lambda vid: rrf_scores[vid], reverse=True)
    return [doc_map[vid] for vid in ranked_ids[:k]]
