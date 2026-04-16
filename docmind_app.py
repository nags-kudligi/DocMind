"""
DocMind — PDF RAG with NVIDIA NIM (LangChain + FAISS).

"""

import os
import re
import tempfile
import unicodedata
from pathlib import Path
from typing import Any, List, Optional

import streamlit as st
from dotenv import load_dotenv
from fpdf import FPDF
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings

load_dotenv()


def _chat_model_name() -> str:
    return os.getenv("DOCMIND_CHAT_MODEL", "meta/llama-3.1-8b-instruct")


def _chat_fallback_model_name() -> Optional[str]:
    raw = os.getenv("DOCMIND_CHAT_MODEL_FALLBACK", "").strip()
    return raw or None


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _retriever_k() -> int:
    """Fewer retrieved chunks → smaller prompt → faster LLM; default 4 (NVDA-NIM style)."""
    raw = os.getenv("DOCMIND_RETRIEVER_K", "4")
    try:
        k = int(raw)
    except ValueError:
        k = 4
    return max(1, min(k, 20))


def _chat_max_tokens() -> Optional[int]:
    """Cap generation length for faster answers (also applies to Summarize). None = client default."""
    raw = os.getenv("DOCMIND_CHAT_MAX_TOKENS")
    if not raw:
        return None
    try:
        return max(128, min(int(raw), 4096))
    except ValueError:
        return None


def _use_mmr() -> bool:
    return _env_bool("DOCMIND_USE_MMR", default=False)


def _mmr_fetch_k() -> int:
    raw = os.getenv("DOCMIND_MMR_FETCH_K", "20")
    try:
        n = int(raw)
    except ValueError:
        n = 20
    return max(4, min(n, 100))


def _mmr_lambda() -> float:
    raw = os.getenv("DOCMIND_MMR_LAMBDA", "0.5")
    try:
        v = float(raw)
    except ValueError:
        v = 0.5
    return max(0.0, min(v, 1.0))


def _rerank_min_hits() -> int:
    raw = os.getenv("DOCMIND_RERANK_MIN_HITS", "0")
    try:
        n = int(raw)
    except ValueError:
        n = 0
    return max(0, min(n, 10))


def _chat_nvidia_for_model(model: str) -> ChatNVIDIA:
    kwargs = {"model": model}
    mt = _chat_max_tokens()
    if mt is not None:
        kwargs["max_tokens"] = mt
    return ChatNVIDIA(**kwargs)


def _make_chat_nvidia() -> Any:
    """Primary ChatNVIDIA, optionally wrapped with LangChain ``.with_fallbacks`` for backup model."""
    primary = _chat_nvidia_for_model(_chat_model_name())
    fb = _chat_fallback_model_name()
    if fb is None:
        return primary
    return primary.with_fallbacks([_chat_nvidia_for_model(fb)])


def _llm_output_text(message) -> str:
    """Normalize LangChain chat message content to a single str (handles str or list blocks)."""
    c = getattr(message, "content", message)
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts: List[str] = []
        for block in c:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                t = block.get("text") or block.get("content")
                if t is not None:
                    parts.append(str(t))
            else:
                parts.append(str(block))
        return "".join(parts)
    return str(c)


def _nvidia_failure_hint(exc: BaseException) -> str:
    """Short hint: local/config vs NVIDIA vs network, from common exception text."""
    s = f"{type(exc).__name__}: {exc}".lower()
    hints: List[str] = []
    if "401" in s or "unauthorized" in s or "invalid api" in s:
        hints.append(
            "**Likely your key/config:** wrong or expired `NVIDIA_API_KEY`, or key not allowed for this API."
        )
    if "403" in s or "forbidden" in s:
        hints.append(
            "**Likely account permissions:** this model or endpoint may not be enabled for your NVIDIA account."
        )
    if ("404" in s or "not found" in s) and "model" in s:
        hints.append(
            "**Check model name:** `DOCMIND_CHAT_MODEL`, fallback, or embedding model id may not exist for your key."
        )
    if "429" in s or "rate limit" in s or "too many requests" in s:
        hints.append(
            "**Quota / throttling:** NVIDIA-side or tier limits — wait and retry."
        )
    if any(x in s for x in ("502", "503", "504", "gateway timeout", "bad gateway")):
        hints.append(
            "**Likely NVIDIA / edge:** gateway overload or slow backend — retry later; include `Nvcf-Reqid` if you contact support."
        )
    if "timeout" in s or "timed out" in s:
        hints.append(
            "**Often ambiguous:** long queue at NVIDIA, slow network, or firewall — try again off-peak or another network."
        )
    if any(
        x in s
        for x in (
            "connection refused",
            "connection reset",
            "name or service not known",
            "getaddrinfo",
            "nodename nor servname",
            "network is unreachable",
        )
    ):
        hints.append(
            "**Likely your machine/network:** DNS, VPN, proxy, or no internet — DocMind never reached NVIDIA."
        )
    if not hints:
        hints.append(
            "**Use the traceback:** Look for HTTP status (`401` = key, `504` = gateway), "
            "and any `Nvcf-Reqid` for NVIDIA support."
        )
    return "\n\n".join(hints)


def _query_terms(text: str) -> List[str]:
    """Simple keyword extraction to boost retrieval for factual questions."""
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    stop = {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "how",
        "many",
        "what",
        "does",
        "are",
        "your",
        "you",
        "about",
        "into",
        "have",
        "has",
        "was",
        "were",
        "when",
        "where",
        "which",
        "could",
        "would",
        "should",
    }
    return [w for w in words if len(w) >= 3 and w not in stop]


def _is_temporal_order_question(question: str) -> bool:
    q = question.lower()
    return any(
        t in q
        for t in (
            "first",
            "earliest",
            "latest",
            "last",
            "most recent",
            "oldest",
            "current",
            "previous",
        )
    )


def _expanded_retrieval_query(question: str) -> str:
    """Expand terse timeline-style questions so retrieval catches resume chronology sections."""
    q = question.strip()
    if not _is_temporal_order_question(q):
        return q
    extra_terms = " timeline employment work history experience date year tenure chronology"
    return q + extra_terms


def _retrieve_context_docs(vectors: FAISS, question: str, k: int) -> List[Document]:
    """Hybrid retrieval: optional MMR diversification + keyword-aware reranking."""
    fetch_k = max(12, k * 4)
    pairs = []
    retrieval_query = _expanded_retrieval_query(question)
    if _use_mmr():
        mmr_docs = vectors.max_marginal_relevance_search(
            retrieval_query,
            k=fetch_k,
            fetch_k=max(_mmr_fetch_k(), fetch_k),
            lambda_mult=_mmr_lambda(),
        )
        pairs = [(doc, 0.0) for doc in mmr_docs]
    else:
        pairs = vectors.similarity_search_with_score(retrieval_query, k=fetch_k)

    terms = _query_terms(question)
    min_hits = _rerank_min_hits()
    is_temporal_q = _is_temporal_order_question(question)
    ranked = []
    for doc, score in pairs:
        txt = normalize_pdf_text(doc.page_content).lower()
        hits = sum(1 for t in terms if t in txt)
        year_hits = len(re.findall(r"(?:19|20)\d{2}", txt))
        temporal_bonus = 1 if is_temporal_q and year_hits > 0 else 0
        if terms and min_hits > 0 and hits < min_hits:
            continue
        ranked.append((hits + temporal_bonus, year_hits, -float(score), doc))
    if not ranked:
        for doc, score in pairs:
            txt = normalize_pdf_text(doc.page_content).lower()
            year_hits = len(re.findall(r"(?:19|20)\d{2}", txt))
            ranked.append((0, year_hits, -float(score), doc))
    ranked.sort(reverse=True, key=lambda x: (x[0], x[1], x[2]))
    return [doc for _, _, _, doc in ranked[:k]]


def normalize_pdf_text(text: str) -> str:
    """Clean common PDF extraction artifacts for better retrieval/reading."""
    text = text.replace("\u00a0", " ")
    text = re.sub(r"-\n(?=\w)", "", text)  # join hyphenated line breaks
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)  # single newlines -> spaces
    text = re.sub(r"\n{3,}", "\n\n", text)  # collapse excessive blank lines
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def save_uploaded_pdfs(uploaded_files) -> List[Path]:
    stored_paths: List[Path] = []
    upload_dir = Path(tempfile.gettempdir()) / "docmind_pdf_uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    for uploaded_file in uploaded_files:
        path = upload_dir / uploaded_file.name
        path.write_bytes(uploaded_file.getbuffer())
        stored_paths.append(path)
    return stored_paths


def build_vector_store(pdf_paths: List[Path]) -> None:
    all_documents = []
    for pdf_path in pdf_paths:
        loader = PyPDFLoader(str(pdf_path))
        all_documents.extend(loader.load())

    if not all_documents:
        raise ValueError("No readable content found in the selected PDF files.")

    for doc in all_documents:
        doc.page_content = normalize_pdf_text(doc.page_content)

    total_loaded = len(all_documents)
    all_documents = all_documents[:30]
    st.session_state["kb_pages_total"] = total_loaded
    st.session_state["kb_pages_indexed"] = len(all_documents)

    # Same splitter settings as NVDA-NIM (700 / 50): smaller chunks → less context per query → faster answers.
    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=50)
    chunks = splitter.split_documents(all_documents)

    embeddings = NVIDIAEmbeddings(model="nvidia/nv-embedqa-e5-v5")
    vectors = FAISS.from_documents(chunks, embeddings)

    st.session_state["vectors"] = vectors
    st.session_state["chunks"] = chunks
    st.session_state.pop("qa_last_response", None)
    st.session_state.pop("last_summary_text", None)


def summarize_documents(llm: ChatNVIDIA, chunks, max_chunks: int = 12) -> str:
    context = "\n\n".join(doc.page_content for doc in chunks[:max_chunks])
    summary_prompt = ChatPromptTemplate.from_template(
        """
You are an expert technical reader. Summarize the provided documents in a concise and useful way.
Include:
1) What the document is about
2) Key skills/concepts/code ideas mentioned
3) Important action items or takeaways
4) A 3-bullet quick recap

If content is unclear, explicitly say so.

Document content:
{context}
"""
    )
    chain = summary_prompt | llm
    return _llm_output_text(chain.invoke({"context": context}))


def summary_to_pdf_bytes(title: str, body: str) -> bytes:
    """Build a simple multi-page PDF (Helvetica / Latin-1 safe text)."""
    if not isinstance(body, str):
        body = _llm_output_text(body)
    if not isinstance(title, str):
        title = str(title)
    # CR/LF-only line endings confuse PDF text drawing; strip NUL bytes.
    body = body.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    title = title.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")

    def _latin1_safe(text: str) -> str:
        text = unicodedata.normalize("NFKD", text)
        return text.encode("latin-1", "replace").decode("latin-1")

    safe_title = _latin1_safe(title)
    safe_body = _latin1_safe(body)
    if not safe_body.strip():
        safe_body = "(No summary text was available to export.)"

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_left_margin(20)
    pdf.set_right_margin(20)
    pdf.add_page()
    w = pdf.epw
    pdf.set_font("Helvetica", "B", 14)
    pdf.multi_cell(w, 8, text=safe_title)
    pdf.ln(4)
    pdf.set_font("Helvetica", "", 11)
    # One block so fpdf2 handles wrapping and page breaks consistently.
    pdf.multi_cell(w, 6, text=safe_body)

    out = pdf.output()
    if isinstance(out, (bytes, bytearray)):
        return bytes(out)
    if isinstance(out, str):
        return out.encode("latin-1", errors="replace")
    return str(out).encode("latin-1", errors="replace")


st.set_page_config(page_title="DocMind — PDF Q&A", layout="wide")
st.title("DocMind")
st.markdown(
    "AI Agent that can answer questions from your PDFs."
)

api_key = os.getenv("NVIDIA_API_KEY")
if not api_key:
    st.error("Missing NVIDIA_API_KEY. Add it to your environment or .env file before continuing.")
    st.stop()

os.environ["NVIDIA_API_KEY"] = api_key
llm = _make_chat_nvidia()

uploaded_files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)
col1, col2 = st.columns(2)

with col1:
    if st.button("Build Knowledge Base", use_container_width=True):
        if not uploaded_files:
            st.warning("Please upload at least one PDF file first.")
        else:
            paths = save_uploaded_pdfs(uploaded_files)
            try:
                with st.spinner("Reading PDFs, chunking, and creating vector index..."):
                    build_vector_store(paths)
                st.success("Knowledge base is ready.")
                if st.session_state.get("kb_pages_total", 0) > 30:
                    st.info(
                        f"Indexed the first **30** of **{st.session_state['kb_pages_total']}** pages "
                        "for this build."
                    )
            except Exception as exc:
                st.error("Failed to build the knowledge base (embeddings). See details below.")
                st.info(_nvidia_failure_hint(exc))
                st.exception(exc)

with col2:
    if st.button("Summarize PDFs", use_container_width=True):
        if "chunks" not in st.session_state:
            st.warning("Build the knowledge base first.")
        else:
            try:
                with st.spinner("Generating summary..."):
                    st.session_state["last_summary_text"] = summarize_documents(
                        llm, st.session_state["chunks"]
                    )
            except Exception as exc:
                st.error("Summary failed. See details below.")
                st.info(_nvidia_failure_hint(exc))
                st.exception(exc)

if st.session_state.get("last_summary_text"):
    st.subheader("Document summary")
    st.write(st.session_state["last_summary_text"])
    _pdf = summary_to_pdf_bytes("DocMind - Document summary", st.session_state["last_summary_text"])
    st.download_button(
        label="Download summary as PDF",
        data=_pdf,
        file_name="docmind_summary.pdf",
        mime="application/pdf",
        use_container_width=True,
    )

st.divider()
st.subheader("Ask your PDFs")
st.caption(
    "Type a question, then press **Ask** or Enter. Use **Clear** to reset the box and hide the last answer."
)

qa_prompt = ChatPromptTemplate.from_template(
    """
Answer the questions based on the provided context only.
Give the most accurate response you can from the context.
Prefer a concise answer when a short answer suffices; expand only when the question needs detail.
If the question asks about order (for example first/latest/current/previous), infer it from years/date ranges in the context.
If dates are partial, state your assumption briefly.
If the answer is not present in the context, say: "I could not find that in the provided PDFs."

Context:
{context}

Question:
{input}
"""
)

# Streamlit disallows mutating a widget-bound key after instantiation in the same run.
# Clear is done via a one-run-later flag.
if st.session_state.pop("qa_clear_requested", False):
    st.session_state["qa_question_field"] = ""

with st.form("qa_form", clear_on_submit=False):
    st.text_input(
        "Ask a question from your PDFs",
        key="qa_question_field",
        placeholder="e.g. What are the main conclusions?",
    )
    ask_col, clear_col = st.columns(2)
    with ask_col:
        ask_clicked = st.form_submit_button("Ask", type="primary", use_container_width=True)
    with clear_col:
        clear_clicked = st.form_submit_button("Clear", use_container_width=True)

if clear_clicked:
    st.session_state["qa_clear_requested"] = True
    st.session_state.pop("qa_last_response", None)
    st.rerun()

if ask_clicked:
    question = (st.session_state.get("qa_question_field") or "").strip()
    if not question:
        st.warning("Type a question first, then click **Ask** (or press Enter).")
    elif "vectors" not in st.session_state:
        st.warning("Build the knowledge base first.")
    else:
        document_chain = create_stuff_documents_chain(llm, qa_prompt)
        try:
            with st.spinner(
                "Searching documents and generating an answer… "
                "(NVIDIA API; often 30s–3 min — not usually an API key issue)"
            ):
                docs = _retrieve_context_docs(
                    st.session_state["vectors"], question, _retriever_k()
                )
                answer = document_chain.invoke({"input": question, "context": docs})
        except Exception as exc:
            st.error("Could not generate an answer. See details below.")
            st.info(_nvidia_failure_hint(exc))
            st.exception(exc)
        else:
            st.session_state["qa_last_response"] = {
                "question": question,
                "answer": _llm_output_text(answer),
                "context": docs,
            }
            st.rerun()

if st.session_state.get("qa_last_response"):
    last = st.session_state["qa_last_response"]
    st.markdown(f"**Question:** {last['question']}")
    st.subheader("Answer")
    st.write(last["answer"])

    with st.expander("Retrieved context (similarity search)"):
        for i, doc in enumerate(last["context"], start=1):
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", "n/a")
            source_name = Path(source).name if source != "unknown" else source
            st.markdown(f"**Chunk {i}** — `{source_name}` (page {page})")
            st.write(normalize_pdf_text(doc.page_content))
            st.divider()
