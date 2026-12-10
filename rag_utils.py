"""Shared prompt templates and context formatting for multimodal RAG."""

from langchain_core.documents import Document

RAG_PROMPT_TEMPLATE = """
You are a helpful assistant answering questions about the uploaded PDF report.
Use ONLY the retrieved context below.
If the answer is not available in the context, say:
"I could not find that information in the report."
Mention page numbers when possible.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""


def format_context(docs: list[Document]) -> str:
    """Format retrieved chunks with page numbers and modality tags."""
    return "\n\n".join(
        f"[Page {int(d.metadata.get('page')) if isinstance(d.metadata.get('page'), (int, float)) else d.metadata.get('page')} | {d.metadata.get('modality', '').upper()}]\n{d.page_content}"
        for d in docs
    )
