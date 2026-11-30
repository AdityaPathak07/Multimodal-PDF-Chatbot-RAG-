import os
import io
import time
import base64
import hashlib
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import fitz
import streamlit as st
from PIL import Image
from dotenv import load_dotenv
from groq import Groq
from pinecone import Pinecone, ServerlessSpec

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()


def get_secret(name):
    try:
        return st.secrets[name]
    except Exception:
        return os.getenv(name)


os.environ["GROQ_API_KEY"] = get_secret("GROQ_API_KEY") or ""
os.environ["PINECONE_API_KEY"] = get_secret("PINECONE_API_KEY") or ""

TEXT_MODEL = "openai/gpt-oss-20b"
VISION_MODEL = "qwen/qwen3.8-27b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
PINECONE_INDEX_NAME = "novacore-multimodal-rag"
IMAGE_ROOT = Path("extracted_images")
IMAGE_ROOT.mkdir(exist_ok=True)

st.set_page_config(page_title="Multimodal PDF Chatbot")
st.subheader("Multimodal QnA PDF Chatbot")

if not (os.environ["GROQ_API_KEY"] and os.environ["PINECONE_API_KEY"]):
    st.error("Set GROQ_API_KEY and PINECONE_API_KEY in .streamlit/secrets.toml or a .env file.")
    st.stop()


# ---------------------------------------------------------------- cached resources
@st.cache_resource
def get_clients():
    groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])
    text_llm = ChatGroq(model=TEXT_MODEL, temperature=0)
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

    if not pc.has_index(PINECONE_INDEX_NAME):
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=len(embeddings.embed_query("dimension check")),
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(PINECONE_INDEX_NAME).status["ready"]:
            time.sleep(2)

    return groq_client, text_llm, embeddings, pc.Index(PINECONE_INDEX_NAME)


groq_client, text_llm, embeddings, index = get_clients()


# ---------------------------------------------------------------- helpers
def image_to_data_uri(image_path):
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        img.thumbnail((1600, 1600))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def summarize_visual(image_path, page_number):
    prompt = f"""
This visual was extracted from page {page_number} of a company report.
Describe the useful business information visible in the visual.
If it is a chart: mention important values, highest/lowest values, and the main trend.
If it is a diagram: identify components and explain the flow or relationships.
Otherwise: describe the useful factual information.
Keep the description concise and factual.
"""
    response = groq_client.chat.completions.create(
        model=VISION_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": image_to_data_uri(image_path)}},
            ],
        }],
        temperature=0,
        max_completion_tokens=500,
    )
    return response.choices[0].message.content.strip()


def extract_documents(pdf_bytes, file_name, image_dir, progress=None):
    pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
    image_dir.mkdir(parents=True, exist_ok=True)
    docs, seen_xrefs = [], set()
    total = len(pdf)

    for page_index in range(total):
        page = pdf[page_index]
        page_no = page_index + 1
        base = {"page": page_no, "source": file_name}

        text = page.get_text("text").strip()
        if text:
            docs.append(Document(page_content=text, metadata={**base, "modality": "text"}))

        try:
            for n, table in enumerate(page.find_tables().tables, start=1):
                df = table.to_pandas()
                if not df.empty:
                    docs.append(Document(
                        page_content=df.to_markdown(index=False),
                        metadata={**base, "modality": "table", "table_number": n},
                    ))
        except Exception:
            pass

        for n, info in enumerate(page.get_images(full=True), start=1):
            xref = info[0]
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)

            img = pdf.extract_image(xref)
            path = image_dir / f"page_{page_no}_image_{n}.{img['ext']}"
            path.write_bytes(img["image"])

            try:
                docs.append(Document(
                    page_content=summarize_visual(path, page_no),
                    metadata={**base, "modality": "visual", "image_path": str(path)},
                ))
            except Exception:
                pass

        if progress:
            progress.progress(page_no / total, text=f"Processing page {page_no}/{total}")

    pdf.close()
    return docs


def get_vectorstore(namespace):
    return PineconeVectorStore(
        index_name=PINECONE_INDEX_NAME,
        embedding=embeddings,
        namespace=namespace,
    )


def process_pdf(pdf_bytes, file_name):
    """Index the PDF once. Same file content -> same namespace -> skipped next time."""
    file_id = hashlib.sha256(pdf_bytes).hexdigest()[:24]
    namespace = f"report-{file_id}"

    if namespace not in (index.describe_index_stats().namespaces or {}):
        bar = st.progress(0.0, text="Processing PDF...")
        docs = extract_documents(pdf_bytes, file_name, IMAGE_ROOT / file_id, bar)
        bar.progress(1.0, text="Indexing...")
        get_vectorstore(namespace).add_documents(docs)
        bar.empty()

    return namespace


# ---------------------------------------------------------------- RAG
rag_prompt = ChatPromptTemplate.from_template("""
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
""")
text_rag_chain = rag_prompt | text_llm | StrOutputParser()

router_prompt = ChatPromptTemplate.from_template("""
Classify the user message. Reply with exactly one word: CHAT or DOCUMENT.

CHAT: greetings, thanks, goodbyes, small talk, or questions about you, the assistant.
DOCUMENT: anything that could be asking about the content of a document.
If unsure, answer DOCUMENT.

Message: {question}
Label:""")
router_chain = router_prompt | text_llm | StrOutputParser()

chat_prompt = ChatPromptTemplate.from_template("""
You are a friendly assistant in a PDF question-answering app.
Reply briefly and naturally to the message below. You can mention that you can
answer questions about the user's uploaded PDF, including its text, tables and charts.

Message: {question}
Reply:""")
chat_chain = chat_prompt | text_llm | StrOutputParser()


def format_context(docs):
    return "\n\n".join(
        f"[Page {d.metadata.get('page')} | {d.metadata.get('modality', '').upper()}]\n{d.page_content}"
        for d in docs
    )


def answer_with_vision(question, context, image_paths):
    content = [{
        "type": "text",
        "text": f"""
You are answering questions about an uploaded PDF report.
Use ONLY the retrieved context and the attached retrieved visuals.

RETRIEVED CONTEXT:
{context}

QUESTION:
{question}

Instructions:
- Answer factually.
- Use the attached visuals when relevant.
- Mention page numbers.
- If the information is missing, say you could not find it.
""",
    }]
    for p in image_paths[:3]:
        content.append({"type": "image_url", "image_url": {"url": image_to_data_uri(p)}})

    response = groq_client.chat.completions.create(
        model=VISION_MODEL,
        messages=[{"role": "user", "content": content}],
        temperature=0,
        max_completion_tokens=900,
    )
    return response.choices[0].message.content.strip()


def ask_rag(question, namespace):
    # Small talk ("hello", "thanks") skips retrieval and gets a normal reply.
    label = router_chain.invoke({"question": question}).strip().upper()
    if label.startswith("CHAT"):
        return chat_chain.invoke({"question": question}).strip(), []

    retriever = get_vectorstore(namespace).as_retriever(search_kwargs={"k": 5})
    docs = retriever.invoke(question)
    context = format_context(docs)

    image_paths = [
        d.metadata["image_path"]
        for d in docs
        if d.metadata.get("modality") == "visual"
        and d.metadata.get("image_path")
        and Path(d.metadata["image_path"]).exists()
    ]

    if image_paths:
        answer = answer_with_vision(question, context, image_paths)
    else:
        answer = text_rag_chain.invoke({"context": context, "question": question})

    return answer, image_paths


# ---------------------------------------------------------------- UI
st.session_state.setdefault("namespace", None)
st.session_state.setdefault("file_name", None)
st.session_state.setdefault("messages", [])

if st.session_state.namespace is None:
    file = st.file_uploader(label="Select your PDF", type="pdf")
    if file:
        st.session_state.namespace = process_pdf(file.getvalue(), file.name)
        st.session_state.file_name = file.name
        st.rerun()
else:
    with st.sidebar:
        st.write(f"**Document:** {st.session_state.file_name}")
        if st.button("Upload a different PDF"):
            st.session_state.namespace = None
            st.session_state.file_name = None
            st.session_state.messages = []
            st.rerun()

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            for p in m.get("images", []):
                st.image(p)

    query = st.chat_input("Ask any query")
    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        st.chat_message("user").markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer, images = ask_rag(query, st.session_state.namespace)
            st.markdown(answer)
            for p in images:
                st.image(p)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "images": images}
        )