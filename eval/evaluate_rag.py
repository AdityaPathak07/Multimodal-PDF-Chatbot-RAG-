"""Evaluate dense vs. hybrid retrieval and LLM-as-judge answer groundedness."""

from __future__ import annotations

import csv
import json
import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq, RateLimitError
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from pinecone import Pinecone

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_utils import RAG_PROMPT_TEMPLATE, format_context  # noqa: E402
from retriever import retrieve_dense, retrieve_hybrid  # noqa: E402

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
PINECONE_INDEX_NAME = "novacore-multimodal-rag"
TEXT_MODEL = "openai/gpt-oss-20b"
JUDGE_MODEL = "openai/gpt-oss-120b"

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = EVAL_DIR / "test_questions.json"
RESULTS_JSON_PATH = EVAL_DIR / "results.json"
MANUAL_REVIEW_CSV_PATH = EVAL_DIR / "manual_review.csv"
REPORT_MD_PATH = EVAL_DIR / "report.md"

_RETRY_AFTER_RE = re.compile(r"try again in ([0-9.]+)s", re.IGNORECASE)


def extract_pages(docs) -> list[int]:
    """Extract integer page numbers from retrieved documents in rank order."""
    pages = []
    for doc in docs:
        pg = doc.metadata.get("page")
        if isinstance(pg, (int, float)):
            pages.append(int(pg))
    return pages


def reciprocal_rank(retrieved_pages: list[int], expected_pages: set[int]) -> float:
    """Compute reciprocal rank of the first retrieved chunk on an expected page."""
    for rank, pg in enumerate(retrieved_pages, start=1):
        if pg in expected_pages:
            return 1.0 / rank
    return 0.0


def _call_with_rate_limit_retry(fn, max_attempts: int = 6):
    """Execute a Groq call with retry/backoff on 429 rate-limit responses."""
    for attempt in range(max_attempts):
        try:
            return fn()
        except RateLimitError as exc:
            if attempt == max_attempts - 1:
                raise
            match = _RETRY_AFTER_RE.search(str(exc))
            wait_s = (float(match.group(1)) + 1.0) if match else (2.0 ** (attempt + 1))
            time.sleep(min(wait_s, 65.0))
    raise RuntimeError("Unreachable")


def judge_groundedness(
    groq_client: Groq,
    question: str,
    context: str,
    answer: str,
    reference_answer: str,
) -> dict:
    """Use an independent LLM judge to verify answer groundedness in context."""
    prompt = f"""You are a strict RAG evaluation judge.
Evaluate the MODEL ANSWER against the RETRIEVED CONTEXT (and check alignment with REFERENCE ANSWER).

QUESTION:
{question}

RETRIEVED CONTEXT:
{context}

REFERENCE ANSWER:
{reference_answer}

MODEL ANSWER:
{answer}

Respond ONLY with valid JSON matching this schema:
{{
  "grounded": true or false,
  "correct": true or false,
  "unsupported_claims": ["list any factual claim in MODEL ANSWER not supported by RETRIEVED CONTEXT, or empty list"],
  "rationale": "concise 1-2 sentence justification"
}}
Rules:
- "grounded" is true ONLY if every factual claim, number, and entity in MODEL ANSWER is directly supported by RETRIEVED CONTEXT (or if the model explicitly says the information was not found).
- "correct" is true if MODEL ANSWER accurately answers QUESTION consistently with RETRIEVED CONTEXT and REFERENCE ANSWER.
"""
    resp = _call_with_rate_limit_retry(
        lambda: groq_client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_completion_tokens=1200,
            response_format={"type": "json_object"},
        )
    )
    raw = resp.choices[0].message.content or "{}"
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {
            "grounded": False,
            "correct": False,
            "unsupported_claims": ["Judge returned non-JSON output"],
            "rationale": raw[:200],
        }
    return {
        "grounded": bool(parsed.get("grounded", False)),
        "correct": bool(parsed.get("correct", False)),
        "unsupported_claims": parsed.get("unsupported_claims", []),
        "rationale": str(parsed.get("rationale", "")).strip(),
    }


def main() -> None:
    load_dotenv(ROOT / ".env")
    groq_api_key = os.environ["GROQ_API_KEY"]
    pinecone_api_key = os.environ["PINECONE_API_KEY"]

    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )
    pc = Pinecone(api_key=pinecone_api_key)
    index = pc.Index(PINECONE_INDEX_NAME)

    groq_client = Groq(api_key=groq_api_key)
    text_llm = ChatGroq(model=TEXT_MODEL, temperature=0, max_tokens=1200)
    rag_chain = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE) | text_llm | StrOutputParser()

    rows = []
    dense_hits = 0
    hybrid_hits = 0
    dense_top1_hits = 0
    hybrid_top1_hits = 0
    dense_rr_sum = 0.0
    hybrid_rr_sum = 0.0
    dense_latencies = []
    hybrid_latencies = []
    grounded_count = 0
    correct_count = 0

    for item in questions:
        qid = item["id"]
        ns = item["namespace"]
        question = item["question"]
        expected = set(item["expected_pages"])

        t0 = time.perf_counter()
        dense_docs = retrieve_dense(index, embeddings, ns, question, k=3)
        dense_dt = time.perf_counter() - t0
        dense_pages = extract_pages(dense_docs)
        dense_hit = any(p in expected for p in dense_pages)
        dense_top1 = bool(dense_pages and dense_pages[0] in expected)
        dense_rr = reciprocal_rank(dense_pages, expected)

        t1 = time.perf_counter()
        hybrid_docs_top3 = retrieve_hybrid(index, embeddings, ns, question, k=3)
        hybrid_dt = time.perf_counter() - t1
        hybrid_pages = extract_pages(hybrid_docs_top3)
        hybrid_hit = any(p in expected for p in hybrid_pages)
        hybrid_top1 = bool(hybrid_pages and hybrid_pages[0] in expected)
        hybrid_rr = reciprocal_rank(hybrid_pages, expected)

        # Generate answer with production k=5 hybrid retrieval and verify groundedness.
        rag_docs = retrieve_hybrid(index, embeddings, ns, question, k=5)
        context = format_context(rag_docs)
        answer = _call_with_rate_limit_retry(
            lambda: rag_chain.invoke({"context": context, "question": question}).strip()
        )
        verdict = judge_groundedness(
            groq_client=groq_client,
            question=question,
            context=context,
            answer=answer,
            reference_answer=item["reference_answer"],
        )

        dense_hits += int(dense_hit)
        hybrid_hits += int(hybrid_hit)
        dense_top1_hits += int(dense_top1)
        hybrid_top1_hits += int(hybrid_top1)
        dense_rr_sum += dense_rr
        hybrid_rr_sum += hybrid_rr
        dense_latencies.append(dense_dt)
        hybrid_latencies.append(hybrid_dt)
        grounded_count += int(verdict["grounded"])
        correct_count += int(verdict["correct"])

        print(
            f"[{qid}] Dense@3={dense_pages} ({'HIT' if dense_hit else 'MISS'}) | "
            f"Hybrid@3={hybrid_pages} ({'HIT' if hybrid_hit else 'MISS'}) | "
            f"Grounded={verdict['grounded']} Correct={verdict['correct']}",
            flush=True,
        )

        rows.append({
            "id": qid,
            "source": item["source"],
            "namespace": ns,
            "modality_target": item["modality_target"],
            "question": question,
            "expected_pages": item["expected_pages"],
            "reference_answer": item["reference_answer"],
            "dense_top3_pages": dense_pages,
            "hybrid_top3_pages": hybrid_pages,
            "dense_hit_at_3": dense_hit,
            "hybrid_hit_at_3": hybrid_hit,
            "dense_top1_hit": dense_top1,
            "hybrid_top1_hit": hybrid_top1,
            "hybrid_k5_pages": extract_pages(rag_docs),
            "answer": answer,
            "judge_grounded": verdict["grounded"],
            "judge_correct": verdict["correct"],
            "judge_unsupported_claims": verdict["unsupported_claims"],
            "judge_rationale": verdict["rationale"],
        })

    n = len(questions)
    summary = {
        "num_questions": n,
        "num_pdfs": len({q["namespace"] for q in questions}),
        "dense_top3_hit_rate_pct": round(100.0 * dense_hits / n, 1),
        "hybrid_top3_hit_rate_pct": round(100.0 * hybrid_hits / n, 1),
        "dense_top3_hits": dense_hits,
        "hybrid_top3_hits": hybrid_hits,
        "dense_top1_hit_rate_pct": round(100.0 * dense_top1_hits / n, 1),
        "hybrid_top1_hit_rate_pct": round(100.0 * hybrid_top1_hits / n, 1),
        "dense_mrr_at_3": round(dense_rr_sum / n, 3),
        "hybrid_mrr_at_3": round(hybrid_rr_sum / n, 3),
        "avg_dense_latency_s": round(sum(dense_latencies) / n, 3),
        "avg_hybrid_latency_s": round(sum(hybrid_latencies) / n, 3),
        "grounded_count": grounded_count,
        "grounded_rate_pct": round(100.0 * grounded_count / n, 1),
        "correct_count": correct_count,
        "correct_rate_pct": round(100.0 * correct_count / n, 1),
        "generator_model": TEXT_MODEL,
        "judge_model": JUDGE_MODEL,
        "embedding_model": EMBEDDING_MODEL,
    }

    RESULTS_JSON_PATH.write_text(
        json.dumps({"summary": summary, "results": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    with MANUAL_REVIEW_CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "id",
                "source",
                "question",
                "expected_pages",
                "dense_top3_pages",
                "hybrid_top3_pages",
                "dense_hit_at_3",
                "hybrid_hit_at_3",
                "answer",
                "judge_grounded",
                "judge_correct",
                "judge_rationale",
            ],
        )
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in writer.fieldnames})

    improved = [r["id"] for r in rows if not r["dense_hit_at_3"] and r["hybrid_hit_at_3"]]
    regressed = [r["id"] for r in rows if r["dense_hit_at_3"] and not r["hybrid_hit_at_3"]]

    report_lines = [
        "# Multimodal RAG Evaluation Report",
        "",
        f"- **Test set:** {n} questions across {summary['num_pdfs']} PDFs",
        f"- **Embedding model:** `{EMBEDDING_MODEL}`",
        f"- **Generator LLM:** `{TEXT_MODEL}`",
        f"- **LLM-as-judge:** `{JUDGE_MODEL}`",
        "",
        "## Retrieval Performance (Top-3)",
        "",
        "| Retriever | Top-3 Page Hit Rate | Top-1 Page Hit Rate | MRR@3 | Avg Latency |",
        "|---|---:|---:|---:|---:|",
        f"| Dense Only (Pinecone) | {summary['dense_top3_hit_rate_pct']}% ({dense_hits}/{n}) | {summary['dense_top1_hit_rate_pct']}% | {summary['dense_mrr_at_3']} | {summary['avg_dense_latency_s']}s |",
        f"| Hybrid (Dense + BM25 RRF) | {summary['hybrid_top3_hit_rate_pct']}% ({hybrid_hits}/{n}) | {summary['hybrid_top1_hit_rate_pct']}% | {summary['hybrid_mrr_at_3']} | {summary['avg_hybrid_latency_s']}s |",
        "",
        f"- **Recovered by Hybrid (Dense MISS -> Hybrid HIT):** {improved or 'None'}",
        f"- **Regressed (Dense HIT -> Hybrid MISS):** {regressed or 'None'}",
        "",
        "## Answer Groundedness & Correctness (k=5 Hybrid)",
        "",
        f"- **Grounded answers (LLM-as-judge):** {grounded_count}/{n} ({summary['grounded_rate_pct']}%)",
        f"- **Correct answers (LLM-as-judge):** {correct_count}/{n} ({summary['correct_rate_pct']}%)",
        "",
        "## Per-Question Breakdown",
        "",
        "| ID | PDF | Expected | Dense@3 | Hybrid@3 | Grounded | Correct |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        d_tag = "HIT" if r["dense_hit_at_3"] else "MISS"
        h_tag = "HIT" if r["hybrid_hit_at_3"] else "MISS"
        report_lines.append(
            f"| {r['id']} | {r['source']} | {r['expected_pages']} | {r['dense_top3_pages']} ({d_tag}) | {r['hybrid_top3_pages']} ({h_tag}) | {r['judge_grounded']} | {r['judge_correct']} |"
        )

    REPORT_MD_PATH.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
