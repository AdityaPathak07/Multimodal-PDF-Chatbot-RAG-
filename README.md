# Multimodal PDF Chatbot (RAG)

![Multimodal PDF RAG Chatbot](./Multimodal%20PDF%20RAG%20Chatbot%20Demo.png)

A Streamlit app where you upload a PDF and chat with it. Unlike a plain text-only PDF chatbot, it extracts and reasons over **text, tables, and charts/images** inside the document using **hybrid retrieval (Pinecone dense vectors + BM25 via Reciprocal Rank Fusion)**.

## Features

- **Upload and chat**: upload any PDF and ask questions in a chat interface.
- **Multimodal extraction**: text, tables (converted to Markdown), and images/charts/diagrams are extracted with PyMuPDF; images are summarized by a vision model.
- **Hybrid retrieval (Dense + BM25 RRF)**: combines semantic search from Pinecone with lexical BM25 matching (`retriever.py`) fused via Reciprocal Rank Fusion, improving exact-term and identifier recall.
- **Answers with visuals**: if retrieved chunks include charts or images, the vision model reads them directly and displays the relevant images in the chat.
- **No duplicate processing**: each PDF is hashed (SHA-256). If the same file was already indexed, extraction, vision summaries, and embedding are skipped.
- **Small-talk handling**: greetings and casual messages skip retrieval and get a friendly reply.
- **Grounded answers**: document questions are answered strictly from retrieved context, citing page numbers when available.

## How it works

```mermaid
flowchart TD
    A[Upload PDF] --> B{Hash already indexed?}
    B -- Yes --> F[Chat]
    B -- No --> C[Extract text, tables, images with PyMuPDF]
    C --> D[Summarize images with vision model]
    D --> E[Embed into Pinecone & cache chunks for BM25]
    E --> F
    F --> G{Small talk?}
    G -- Yes --> H[Friendly reply]
    G -- No --> I[Hybrid retrieval: Dense + BM25 RRF top-5]
    I --> J{Visuals retrieved?}
    J -- Yes --> K[Vision model answers with images]
    J -- No --> L[Text model answers]
```

## Tech stack

| Part | Tool |
|---|---|
| UI | Streamlit |
| PDF parsing | PyMuPDF (`fitz`) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (Hugging Face) |
| Vector database | Pinecone (serverless) |
| Hybrid retrieval | Pinecone Dense + Okapi BM25 (`retriever.py`) with RRF |
| Text LLM | Groq (`openai/gpt-oss-20b`) |
| Vision LLM | Groq (`qwen/qwen3.8-27b`) |
| Orchestration | LangChain |

## Project structure

```
.
├── main.py                              # Streamlit app & multimodal ingestion/QA pipeline
├── retriever.py                         # Hybrid retriever (Pinecone dense + BM25 + RRF) & chunk cache
├── rag_utils.py                         # Shared RAG prompt template and context formatter
├── requirements.txt                     # Python dependencies
├── tests/
│   └── test_retriever.py                # Unit tests for BM25, RRF fusion, caching, and formatting
├── eval/
│   ├── evaluate_rag.py                  # Dense vs. Hybrid retrieval & LLM-as-judge evaluation script
│   ├── test_questions.json              # 25 benchmark questions across 4 PDFs
│   ├── results.json                     # Full evaluation outputs
│   ├── manual_review.csv                # CSV export for manual answer review
│   └── report.md                        # Evaluation summary report
├── Multimodal PDF RAG Chatbot Demo.png  # Project banner
├── LICENSE
├── .gitignore
└── README.md
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/AdityaPathak07/Multimodal-PDF-Chatbot-RAG-.git
cd Multimodal-PDF-Chatbot-RAG-
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your API keys

You need a [Groq](https://console.groq.com) API key and a [Pinecone](https://www.pinecone.io) API key.

Create `.streamlit/secrets.toml`:

```toml
GROQ_API_KEY = "your_groq_key"
PINECONE_API_KEY = "your_pinecone_key"
```

Alternatively, create a `.env` file in the project root:

```
GROQ_API_KEY=your_groq_key
PINECONE_API_KEY=your_pinecone_key
```

> Never commit these files. They are already listed in `.gitignore`.

### 5. Run the app

```bash
streamlit run main.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`).

## Testing & Evaluation

Run unit tests (uses in-memory fakes; no API keys required):

```bash
python -m unittest discover -s tests -v
```

### Benchmark Results (`eval/report.md`)

Evaluated on 25 questions across 4 PDFs using `openai/gpt-oss-20b` (generator) and `openai/gpt-oss-120b` (LLM-as-judge):

| Retriever | Top-3 Page Hit Rate | Top-1 Page Hit Rate | MRR@3 | Avg Latency |
|---|---:|---:|---:|---:|
| Dense Only (Pinecone) | 96.0% (24/25) | 80.0% | 0.873 | 0.39s |
| Hybrid (Dense + BM25 RRF) | 100.0% (25/25) | 88.0% | 0.933 | 0.50s |

- **Answer correctness (k=5 Hybrid):** 25/25 (100.0%)
- **Answer groundedness (k=5 Hybrid):** 23/25 (92.0%)

To re-run the evaluation against your own Pinecone index and namespaces (with `.env` configured):

```bash
python eval/evaluate_rag.py
```

## Configuration

These values are set at the top of `main.py`:

| Setting | Default | Notes |
|---|---|---|
| `TEXT_MODEL` | `openai/gpt-oss-20b` | Must be available on your Groq account |
| `VISION_MODEL` | `qwen/qwen3.8-27b` | Must support image input on your Groq account |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | If you change it, use a new Pinecone index (the vector dimension changes) |
| `PINECONE_INDEX_NAME` | `novacore-multimodal-rag` | Created automatically if missing |

## Notes and limitations

- Every unique PDF is stored in its own Pinecone namespace (`report-<file-hash>`) and stays there. Delete old namespaces from the Pinecone console if you want to clean up.
- Local BM25 chunk caches are stored in `chunk_cache/<namespace>.json` (and hydrated automatically from Pinecone if missing).
- Extracted images are saved locally in `extracted_images/<file-hash>/`. If this folder is deleted, previously indexed PDFs still answer from text and tables, but charts won't be shown or sent to the vision model.
- Scanned PDFs (pages that are only images of text) are not OCR'd. Text extraction works on PDFs with a real text layer.
- Questions unrelated to the PDF get `"I could not find that information in the report."` by design.
- Image summarization makes one vision-model call per unique image, so large image-heavy PDFs take longer and use more API quota on the first upload.

## License

This project is licensed under the [MIT License](LICENSE).
