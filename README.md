# Multimodal PDF Chatbot (RAG)

A Streamlit app where you upload a PDF and chat with it. Unlike a plain text-only PDF chatbot, it understands **text, tables, and charts/images** inside the document.

## Features

- **Upload and chat**: upload any PDF and ask questions in a chat interface.
- **Multimodal understanding**: text, tables, and images/charts/diagrams are all extracted and made searchable. Images are summarized by a vision model.
- **Answers with visuals**: if a retrieved result is a chart or image, the vision model reads it and the image is shown in the chat.
- **No duplicate processing**: each PDF is hashed (SHA-256). If the same file was already indexed, extraction, vision summaries, and embedding are skipped.
- **Small-talk handling**: greetings like "hello" get a friendly reply instead of a "not found" message, and skip retrieval.
- **Grounded answers**: document questions are answered only from the retrieved context, with page numbers when possible.

## How it works

```mermaid
flowchart TD
    A[Upload PDF] --> B{Hash already indexed?}
    B -- Yes --> F[Chat]
    B -- No --> C[Extract text, tables, images with PyMuPDF]
    C --> D[Summarize images with vision model]
    D --> E[Embed and store in Pinecone namespace]
    E --> F
    F --> G{Small talk?}
    G -- Yes --> H[Friendly reply]
    G -- No --> I[Retrieve top 5 chunks from Pinecone]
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
| Text LLM | Groq (`openai/gpt-oss-20b`) |
| Vision LLM | Groq (`qwen/qwen3.8-27b`) |
| Orchestration | LangChain |

## Project structure

```
.
├── main_streamlit.py     # Streamlit app
├── requirements.txt
├── .gitignore
├── README.md
└── .streamlit/
    └── secrets.toml      # your API keys (NOT committed)
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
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
streamlit run main_streamlit.py
```

Open the URL shown in the terminal (usually http://localhost:8501).

## Usage

1. Upload a PDF.
2. Wait while it is processed (progress bar). This only happens the first time a given file is uploaded.
3. Ask questions, for example:
   - "What does the company do?"
   - "Which region had the highest revenue growth?"
   - "Summarize the chart on page 4."
4. Use **Upload a different PDF** in the sidebar to switch documents.

## Configuration

These values are set at the top of `main_streamlit.py`:

| Setting | Default | Notes |
|---|---|---|
| `TEXT_MODEL` | `openai/gpt-oss-20b` | Must be available on your Groq account |
| `VISION_MODEL` | `qwen/qwen3.8-27b` | Must support image input on your Groq account |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | If you change it, use a new Pinecone index (the vector dimension changes) |
| `PINECONE_INDEX_NAME` | `novacore-multimodal-rag` | Created automatically if missing |

## Notes and limitations

- Every unique PDF is stored in its own Pinecone namespace (`report-<file-hash>`) and stays there. Delete old namespaces from the Pinecone console if you want to clean up.
- Extracted images are saved locally in `extracted_images/<file-hash>/`. If this folder is deleted, previously indexed PDFs still answer from text and tables, but charts won't be shown or sent to the vision model.
- Scanned PDFs (pages that are only images of text) are not OCR'd. Text extraction works on PDFs with a real text layer.
- Questions unrelated to the PDF get "I could not find that information in the report." by design.
- Image summarization makes one vision-model call per unique image, so large image-heavy PDFs take longer and use more API quota on the first upload.

## License

Add a license of your choice (for example MIT) before publishing.