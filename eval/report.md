# Multimodal RAG Evaluation Report

- **Test set:** 25 questions across 4 PDFs
- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Generator LLM:** `openai/gpt-oss-20b`
- **LLM-as-judge:** `openai/gpt-oss-120b`

## Retrieval Performance (Top-3)

| Retriever | Top-3 Page Hit Rate | Top-1 Page Hit Rate | MRR@3 | Avg Latency |
|---|---:|---:|---:|---:|
| Dense Only (Pinecone) | 96.0% (24/25) | 80.0% | 0.873 | 0.39s |
| Hybrid (Dense + BM25 RRF) | 100.0% (25/25) | 88.0% | 0.933 | 0.5s |

- **Recovered by Hybrid (Dense MISS -> Hybrid HIT):** ['q08']
- **Regressed (Dense HIT -> Hybrid MISS):** None

## Answer Groundedness & Correctness (k=5 Hybrid)

- **Grounded answers (LLM-as-judge):** 23/25 (92.0%)
- **Correct answers (LLM-as-judge):** 25/25 (100.0%)

## Per-Question Breakdown

| ID | PDF | Expected | Dense@3 | Hybrid@3 | Grounded | Correct |
|---|---|---|---|---|---|---|
| q01 | NovaCore_Multimodal_Company_Report_2026.pdf | [1] | [1, 8, 6] (HIT) | [1, 6, 8] (HIT) | True | True |
| q02 | NovaCore_Multimodal_Company_Report_2026.pdf | [3] | [3, 4, 4] (HIT) | [3, 4, 3] (HIT) | True | True |
| q03 | NovaCore_Multimodal_Company_Report_2026.pdf | [4] | [4, 2, 4] (HIT) | [4, 4, 4] (HIT) | True | True |
| q04 | NovaCore_Multimodal_Company_Report_2026.pdf | [5] | [5, 5, 3] (HIT) | [5, 5, 3] (HIT) | True | True |
| q05 | NovaCore_Multimodal_Company_Report_2026.pdf | [6] | [7, 6, 9] (HIT) | [6, 6, 9] (HIT) | True | True |
| q06 | NovaCore_Multimodal_Company_Report_2026.pdf | [8] | [8, 2, 8] (HIT) | [8, 8, 2] (HIT) | True | True |
| q07 | Harness Engineering - Anatomy, Architecture, and Evolution of Coding Agents.pdf | [9] | [9, 9, 8] (HIT) | [9, 9, 8] (HIT) | True | True |
| q08 | Harness Engineering - Anatomy, Architecture, and Evolution of Coding Agents.pdf | [14, 77] | [51, 13, 61] (MISS) | [17, 51, 14] (HIT) | True | True |
| q09 | Harness Engineering - Anatomy, Architecture, and Evolution of Coding Agents.pdf | [21, 77] | [21, 77, 20] (HIT) | [21, 20, 77] (HIT) | True | True |
| q10 | Harness Engineering - Anatomy, Architecture, and Evolution of Coding Agents.pdf | [28] | [28, 55, 55] (HIT) | [28, 55, 55] (HIT) | True | True |
| q11 | Harness Engineering - Anatomy, Architecture, and Evolution of Coding Agents.pdf | [32] | [32, 69, 72] (HIT) | [32, 72, 53] (HIT) | True | True |
| q12 | Harness Engineering - Anatomy, Architecture, and Evolution of Coding Agents.pdf | [21, 42] | [21, 20, 15] (HIT) | [21, 42, 20] (HIT) | True | True |
| q13 | Harness Engineering - Anatomy, Architecture, and Evolution of Coding Agents.pdf | [69] | [69, 35, 60] (HIT) | [69, 35, 60] (HIT) | True | True |
| q14 | 1789481555-1222-Module-14---Asynchronous-Systems.pdf | [9] | [9, 11, 11] (HIT) | [9, 11, 25] (HIT) | True | True |
| q15 | 1789481555-1222-Module-14---Asynchronous-Systems.pdf | [10] | [10, 10, 30] (HIT) | [10, 10, 10] (HIT) | True | True |
| q16 | 1789481555-1222-Module-14---Asynchronous-Systems.pdf | [16] | [16, 15, 38] (HIT) | [16, 15, 38] (HIT) | True | True |
| q17 | 1789481555-1222-Module-14---Asynchronous-Systems.pdf | [20] | [21, 20, 19] (HIT) | [21, 20, 19] (HIT) | True | True |
| q18 | 1789481555-1222-Module-14---Asynchronous-Systems.pdf | [25] | [25, 26, 25] (HIT) | [25, 25, 26] (HIT) | True | True |
| q19 | 1789481555-1222-Module-14---Asynchronous-Systems.pdf | [38] | [38, 16, 44] (HIT) | [38, 45, 16] (HIT) | True | True |
| q20 | UI5_YAsh.pdf | [6] | [13, 2, 6] (HIT) | [2, 6, 13] (HIT) | False | True |
| q21 | UI5_YAsh.pdf | [21] | [21, 20, 24] (HIT) | [21, 20, 22] (HIT) | True | True |
| q22 | UI5_YAsh.pdf | [33] | [33, 32, 24] (HIT) | [33, 48, 16] (HIT) | True | True |
| q23 | UI5_YAsh.pdf | [41] | [41, 46, 37] (HIT) | [41, 46, 11] (HIT) | True | True |
| q24 | UI5_YAsh.pdf | [53] | [53, 13, 14] (HIT) | [53, 13, 2] (HIT) | False | True |
| q25 | UI5_YAsh.pdf | [59] | [13, 59, 2] (HIT) | [59, 2, 13] (HIT) | True | True |
