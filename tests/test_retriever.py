"""Unit tests for BM25, hybrid RRF fusion, chunk caching, and context formatting."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from langchain_core.documents import Document

from rag_utils import format_context
from retriever import BM25Okapi, load_namespace_chunks, retrieve_hybrid, save_namespace_chunks, tokenize


class _DummyEmbeddings:
    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]


class _FakeIndex:
    def __init__(self, dense_matches: list[tuple[str, float, dict]], all_records: dict[str, dict]):
        self._dense_matches = dense_matches
        self._all_records = all_records
        self.list_called = False

    def query(self, namespace: str, vector: list[float], top_k: int, include_metadata: bool):
        matches = [
            SimpleNamespace(id=vid, score=score, metadata=meta)
            for vid, score, meta in self._dense_matches[:top_k]
        ]
        return SimpleNamespace(matches=matches)

    def list(self, namespace: str):
        self.list_called = True
        yield list(self._all_records.keys())

    def fetch(self, ids: list[str], namespace: str):
        vectors = {
            vid: SimpleNamespace(metadata=self._all_records[vid])
            for vid in ids
            if vid in self._all_records
        }
        return SimpleNamespace(vectors=vectors)


class TestRetriever(unittest.TestCase):
    def test_tokenize_and_bm25_ranks_exact_match_first(self) -> None:
        self.assertEqual(tokenize("Codex::spawn() v2.1"), ["codex", "spawn", "v2", "1"])
        self.assertEqual(
            tokenize("What does FuturesOrdered do?", remove_stopwords=True),
            ["futuresordered"],
        )
        bm25 = BM25Okapi([
            "General overview of asynchronous loops in Python.",
            "Codex::spawn() initializes a Tokio async Session and submit_with_id() queues turns.",
            "SAP UI5 routing and manifest configuration.",
        ])
        scores = bm25.get_scores("What does submit_with_id() do in Codex?")
        self.assertEqual(scores.index(max(scores)), 1)

    def test_hybrid_rrf_promotes_lexical_hit_missed_by_dense(self) -> None:
        records = {
            "d1": {"page": 2, "modality": "text", "text": "Generic intro about agents."},
            "d2": {"page": 5, "modality": "text", "text": "More generic info about workflows."},
            "d3": {"page": 9, "modality": "text", "text": "Another unrelated paragraph."},
            "d4": {"page": 28, "modality": "text", "text": "Hermes uses tool_search, tool_describe, and tool_call."},
        }
        # Dense ranker ranks d1, d2, d3 above d4.
        dense_matches = [
            ("d1", 0.90, records["d1"]),
            ("d2", 0.85, records["d2"]),
            ("d3", 0.80, records["d3"]),
            ("d4", 0.20, records["d4"]),
        ]
        index = _FakeIndex(dense_matches=dense_matches, all_records=records)

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = Path(tmpdir)
            docs = retrieve_hybrid(
                index=index,
                embeddings=_DummyEmbeddings(),
                namespace="ns-test",
                query="tool_describe tool_call Hermes",
                k=3,
                cache_dir=cache_dir,
            )
            self.assertTrue(index.list_called)
            self.assertIn(28, [d.metadata["page"] for d in docs])

            # Second call should read from cache without re-listing Pinecone.
            index.list_called = False
            cached = load_namespace_chunks(index, "ns-test", cache_dir=cache_dir)
            self.assertFalse(index.list_called)
            self.assertEqual(len(cached), 4)

    def test_save_chunks_and_format_context(self) -> None:
        docs = [
            Document(page_content="Table content", metadata={"page": 4.0, "modality": "table"}),
            Document(page_content="Visual summary", metadata={"page": 6, "modality": "visual"}),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = Path(tmpdir)
            save_namespace_chunks("ns-save", docs, ids=["id-1", "id-2"], cache_dir=cache_dir)
            loaded = load_namespace_chunks(index=None, namespace="ns-save", cache_dir=cache_dir)
            self.assertEqual([vid for vid, _ in loaded], ["id-1", "id-2"])

        formatted = format_context(docs)
        self.assertIn("[Page 4 | TABLE]", formatted)
        self.assertIn("[Page 6 | VISUAL]", formatted)


if __name__ == "__main__":
    unittest.main()
