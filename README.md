# DocMind — PDF Q&A and Summarization

An intelligent PDF assistant that helps you build a searchable knowledge base from your documents, ask grounded questions, and generate downloadable summaries.

## Features

- PDF upload and parsing with `PyPDFLoader`
- Text cleanup for better retrieval quality
- FAISS vector index with NVIDIA embeddings (`nvidia/nv-embedqa-e5-v5`)
- Grounded Q&A using LangChain retrieval + NVIDIA chat models
- Optional chat fallback model via `with_fallbacks()`
- One-click PDF summary export
- Clear in-app diagnostics for common NVIDIA/API/network failures

## Architecture

**Single-page Streamlit RAG app:**

- **Ingestion Layer:** PDF upload + extraction + normalization
- **Indexing Layer:** chunking + embedding + FAISS in-memory vector store
- **Reasoning Layer:** NVIDIA chat model with optional fallback
- **UX Layer:** Build KB, Summarize, Ask, context inspector, PDF download

## Quick Start

### Prerequisites

- Python 3.9+
- NVIDIA API key with model access
- Internet access to NVIDIA endpoints

### Installation

```bash
# 1) Clone / open project
cd DocMind

# 2) Create environment
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3) Install dependencies
pip install -r requirements.txt
```

### Configure `.env`

```bash
# Required
NVIDIA_API_KEY=your_key_here

# Optional tuning
DOCMIND_RETRIEVER_K=8
DOCMIND_CHAT_MAX_TOKENS=512
DOCMIND_CHAT_MODEL=meta/llama-3.1-8b-instruct
DOCMIND_CHAT_MODEL_FALLBACK=meta/llama-3.2-3b-instruct
```

### Run

```bash
streamlit run docmind_app.py
```

Open: `http://localhost:8501`

## Usage

1. Upload one or more PDFs
2. Click **Build Knowledge Base**
3. Click **Summarize PDFs** (optional)
4. Ask questions in **Ask your PDFs**
5. Expand **Retrieved context** to verify evidence
6. Download summary as PDF if needed

## Screenshots

### Upload and Build Knowledge Base
![Upload and build](assets/screenshots/upload-build.png)

### Ask Questions from PDFs
![Q&A result](assets/screenshots/qa-result.png)

### Document Summary
![Summary view](assets/screenshots/summary-view.png)

### Downloaded Summary PDF
![Summary PDF](assets/screenshots/summary-pdf.png)

## How Retrieval Works

- PDFs are normalized and chunked using `RecursiveCharacterTextSplitter` (`700/50`)
- Indexing currently uses the first 30 loaded pages
- Ask flow uses hybrid retrieval:
  - semantic candidate retrieval from FAISS (or optional MMR diversification)
  - keyword-aware reranking
  - top `k` chunks passed to LLM

## Environment Variables

| Variable | Default | Purpose |
|---|---:|---|
| `NVIDIA_API_KEY` | - | Required API key |
| `DOCMIND_RETRIEVER_K` | `4` | Chunks sent to LLM per question |
| `DOCMIND_USE_MMR` | `false` | Enable MMR retrieval diversification before rerank |
| `DOCMIND_MMR_FETCH_K` | `20` | Candidate pool size for MMR |
| `DOCMIND_MMR_LAMBDA` | `0.5` | MMR relevance/diversity balance (0..1) |
| `DOCMIND_RERANK_MIN_HITS` | `0` | Minimum keyword hits to keep chunk (0 disables filter) |
| `DOCMIND_CHAT_MAX_TOKENS` | model default | Cap output length for speed/cost |
| `DOCMIND_CHAT_MODEL` | `meta/llama-3.1-8b-instruct` | Primary chat model |
| `DOCMIND_CHAT_MODEL_FALLBACK` | empty | Backup chat model on primary failure |

## Troubleshooting

### Slow response but no error

- Usually NVIDIA queue/load or network latency
- Increase retrieval precision (`DOCMIND_RETRIEVER_K`) carefully
- Lower answer length (`DOCMIND_CHAT_MAX_TOKENS`)

### Common error patterns

| Signal | Likely cause |
|---|---|
| `401 Unauthorized` | Invalid/missing API key or permission issue |
| `429` | Rate limiting / quota |
| `502/503/504` | NVIDIA backend/gateway instability |
| DNS / connection errors | Local network / VPN / firewall |

The app surfaces diagnostic hints and traceback details in the UI.

## Project Structure

```text
DocMind/
├── docmind_app.py     # Streamlit app (ingest, index, summarize, QA)
├── requirements.txt   # Python dependencies
└── .env               # Local secrets and config (not committed)
```

## Technology Stack

- Streamlit
- LangChain
- FAISS
- PyPDF / PyPDFLoader
- NVIDIA AI Endpoints (`langchain-nvidia-ai-endpoints`)
- fpdf2

## Notes

- Index is stored in Streamlit session memory (not persisted by default)
- Hard refresh/new session requires rebuilding KB
- Scanned image-only PDFs may need OCR upstream for best results

## Author
Nagashree Kudligi Nagaraja