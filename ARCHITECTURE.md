# DocMind Architecture

## Overview

DocMind is a Streamlit-based, RAG-powered GenAI application for PDF-grounded question answering and summarization.

The system combines:

- PDF ingestion and text normalization
- Chunking + vector indexing
- Hybrid retrieval (semantic + keyword-aware reranking)
- NVIDIA hosted embeddings and chat models
- Session-state UX for Q&A and summary export

to provide grounded responses from uploaded PDFs.

The architecture is designed to be:

- Lightweight
- Modular
- API-driven
- Retrieval-first

---

## High-Level Architecture

User (Browser / Streamlit UI)
        |
        v
PDF Upload + Question Input
        |
        v
Streamlit App (`docmind_app.py`)
        |
        +--> Ingestion Pipeline
        |      (PyPDFLoader -> normalize -> chunk)
        |
        +--> Vector Index Pipeline
        |      (NVIDIAEmbeddings -> FAISS)
        |
        +--> Summarization Pipeline
        |      (ChatNVIDIA -> summary text -> PDF export)
        |
        +--> Q&A Pipeline
               (Hybrid retrieval -> ChatNVIDIA -> answer + context)
        |
        v
Rendered Answer / Summary / Retrieved Chunks

---

## Core Architecture Layers

## 1) Presentation Layer

Technology:
- Streamlit

Responsibilities:
- Accept PDF uploads
- Trigger Build / Summarize / Ask actions
- Display answers and retrieved context chunks
- Provide summary download as PDF
- Surface user-friendly error hints for API/network failures

Key UI actions in `docmind_app.py`:
- `Build Knowledge Base`
- `Summarize PDFs`
- `Ask` / `Clear`

---

## 2) Document Ingestion Layer

Components:
- `save_uploaded_pdfs()`
- `PyPDFLoader`
- `normalize_pdf_text()`

Responsibilities:
- Save uploaded files into a temp folder
- Extract page text from PDF
- Normalize extraction artifacts:
  - non-breaking spaces
  - hyphenated line breaks
  - single-line break flattening
  - whitespace cleanup

Note:
- Current indexing scope is capped to the first 30 loaded pages/documents.

---

## 3) Chunking and Indexing Layer

Components:
- `RecursiveCharacterTextSplitter`
- `NVIDIAEmbeddings(model="nvidia/nv-embedqa-e5-v5")`
- `FAISS.from_documents()`

Responsibilities:
- Split normalized content into overlapping chunks
  - `chunk_size=700`
  - `chunk_overlap=50`
- Create embeddings via NVIDIA API
- Build in-memory FAISS index

State outputs (stored in Streamlit session):
- `vectors`
- `chunks`
- `kb_pages_total`
- `kb_pages_indexed`

---

## 4) Retrieval Layer (Hybrid)

Components:
- `_retrieve_context_docs()`
- `vectors.similarity_search_with_score()`
- `_query_terms()`

Responsibilities:
- Fetch semantic candidates (`fetch_k = max(12, k*4)`)
- Extract query terms from user question
- Rerank candidates by:
  1. keyword hit count
  2. similarity score
- Return top `k` context chunks for generation

This hybrid strategy improves factual recall for questions where pure semantic top-k may miss explicit lines (for example, numeric facts like interview counts).

---

## 5) Generation Layer

Components:
- `ChatNVIDIA`
- `create_stuff_documents_chain()`
- `ChatPromptTemplate`
- `_make_chat_nvidia()` with optional fallback via `with_fallbacks()`

Responsibilities:
- Answer questions using only retrieved context
- Generate document summaries from selected chunks
- Support primary + optional fallback chat model:
  - `DOCMIND_CHAT_MODEL`
  - `DOCMIND_CHAT_MODEL_FALLBACK`

Output handling:
- `_llm_output_text()` normalizes message content to plain text across response formats.

---

## 6) Summary Export Layer

Components:
- `summary_to_pdf_bytes()`
- `FPDF`

Responsibilities:
- Convert generated summary text into downloadable PDF
- Normalize line endings and strip NUL chars
- Ensure Latin-1-safe output for stable PDF rendering

---

## 7) State and Interaction Layer

Primary storage:
- `st.session_state`

Session keys include:
- `vectors`, `chunks`
- `qa_question_field`
- `qa_last_response`
- `last_summary_text`
- `qa_clear_requested`

Behavior:
- Build resets stale Q&A/summary state
- Clear removes only current question/answer view (knowledge base remains)
- Knowledge base is session-memory only (no persistent on-disk index by default)

---

## 8) Error Diagnostics Layer

Component:
- `_nvidia_failure_hint()`

Responsibilities:
- Interpret exception patterns and classify probable source:
  - key/config issues (`401`)
  - permission/model access (`403`/`404`)
  - quota (`429`)
  - gateway/service instability (`502/503/504`)
  - local network/VPN/DNS issues

The app displays these hints above traceback details in UI for Build, Summarize, and Ask failures.

---

## Request Lifecycle Examples

## A) Build Knowledge Base

1. User uploads PDF(s)
2. User clicks **Build Knowledge Base**
3. App loads + normalizes PDF pages
4. App applies 30-page cap
5. App chunks text (700/50)
6. App calls NVIDIA embeddings API
7. App builds FAISS index
8. App stores vectors/chunks in session

---

## B) Ask a Question

1. User enters question and clicks **Ask**
2. App retrieves semantic candidates from FAISS
3. App reranks candidates by keyword overlap + score
4. App invokes chat chain with selected context chunks
5. App stores answer + retrieved docs in session
6. UI renders answer and context chunks (source/page metadata)

---

## C) Summarize and Export

1. User clicks **Summarize PDFs**
2. App summarizes selected chunks via ChatNVIDIA
3. App stores summary text in session
4. User clicks **Download summary as PDF**
5. App converts summary text to PDF bytes and downloads

---

## Security

- API keys are read from environment (`.env`), not hardcoded in source
- Errors are surfaced with diagnostics but still show explicit traceback details for debugging
- Recommended:
  - keep `.env` out of version control
  - rotate compromised keys immediately

---

## Scalability and Future Enhancements

Potential improvements:

- Persistent FAISS index on disk (avoid rebuilds after refresh)
- Configurable page cap and chunking strategy
- OCR pipeline for image-only/scanned PDFs
- Reranker model for improved answer grounding
- Citation-first/strict factual mode
- Async or queued ingestion for larger corpora
- Multi-document collection management

---

## Project Structure

DocMind/

- `docmind_app.py` - Main Streamlit app (UI + ingestion + retrieval + generation)
- `README.md` - Project overview and usage
- `ARCHITECTURE.md` - This architecture document
- `requirements.txt` - Python dependencies
- `.env` - Local configuration and secrets

---

## Summary

DocMind implements a compact RAG architecture centered on:

- deterministic preprocessing and indexing,
- hybrid retrieval for better factual recall,
- grounded generation using NVIDIA-hosted models,
- clear UI diagnostics for operational issues.

It is optimized for practical PDF Q&A workflows while remaining easy to run and extend in a single-file app architecture.
