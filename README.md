<div align="center">
  <h1>🧠 Hybrid Search RAG Pipeline</h1>
  <p><i>An enterprise-grade, fully zero-cost Retrieval-Augmented Generation (RAG) system built with FastAPI, ChromaDB, and Google Gemini.</i></p>

  [![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://python.org)
  [![FastAPI](https://img.shields.io/badge/FastAPI-0.111.0-009688.svg?logo=fastapi)](https://fastapi.tiangolo.com)
  [![Docker](https://img.shields.io/badge/Docker-Supported-2496ED.svg?logo=docker)](https://docker.com)
  [![License](https://img.shields.io/badge/License-MIT-green.svg)](#)
</div>

---

## 📖 Overview

The **Ultimate RAG Pipeline** is a highly optimized, scalable backend designed to allow users to upload massive documents and query them naturally. It goes far beyond standard vector search by implementing **Multimodal RAG** (processing tables, charts, and diagrams), a **Knowledge Graph** (GraphRAG) for multi-hop reasoning, and an **Agentic Self-Correcting Loop** to ensure perfectly grounded answers.

Best of all, this entire stack is designed to be **Zero-Cost**—leveraging powerful open-source local models for embeddings and reranking, alongside Google's free-tier Gemini 2.0 Flash API for generation, vision, and extraction.

## 📸 Web Interface

*(Place a screenshot of your beautiful dark-mode UI here! Save it as `ui-screenshot.png` in an `assets` folder)*
![Hybrid Search Web UI](assets/ui-screenshot.png)

## ✨ Key Features

- **📊 Multimodal RAG**: Uses Gemini Vision and pdfplumber to extract and index charts, diagrams, and tables as first-class searchable chunks.
- **🕸️ GraphRAG**: Automatically builds a Knowledge Graph of entity-relationship triples during ingestion for global multi-hop reasoning.
- **🤖 Agentic Self-Correction**: If the LLM doesn't find the answer, it autonomously rewrites your query and searches again to ensure groundedness.
- **🧠 Contextual Chunking**: Text chunks are prepended with document and page-level metadata for massive precision boosts.
- **💬 Conversation Memory**: Remembers chat history so you can ask follow-up questions naturally.
- **🌐 Streaming Responses**: Streams tokens to the UI in real-time via Server-Sent Events (SSE).
- **⚡ Blazing Fast Ingestion**: Supports PDF, DOCX, PPTX, CSV, Excel, HTML, and Markdown.
- **🔍 Hybrid Retrieval System**: Combines semantic understanding (Dense via `bge-base`) with exact keyword matching (Sparse via `BM25`).
- **🎯 Advanced Reranking**: Uses a cross-encoder to re-score and perfectly order retrieved contexts.

## 🏗️ Architecture

## 🏗️ Architecture

```mermaid
graph TD
    subgraph Ingestion Pipeline
        A[Document PDF/PPTX/CSV] --> B[Multimodal Extraction]
        B --> C[Visual/Table/Text Chunks]
        C --> D[BGE Embedding GPU]
        D --> E[(ChromaDB Dense)]
        C --> F[(BM25 Sparse)]
        C --> G[Entity Extraction]
        G --> H[(Knowledge Graph)]
    end

    subgraph Query Pipeline
        Q[User Query] --> I[Agentic Query Rewriter]
        I --> J[Dense Search]
        I --> K[Sparse Search]
        I --> L[Graph Traversal]
        J & K & L --> M[Reciprocal Rank Fusion]
        M --> N[Cross-Encoder Reranker]
        N --> O[Gemini 2.0 Flash Stream]
        O --> P[Grounded Answer w/ Citations]
    end
```

## 🛠️ Technology Stack

| Component | Technology | Description |
|-----------|------------|-------------|
| **Core API** | FastAPI | High-performance async web framework |
| **Vector DB** | ChromaDB | Open-source vector database |
| **Embeddings** | SentenceTransformers | `BAAI/bge-base-en-v1.5` running locally via PyTorch |
| **Sparse Index** | Rank-BM25 | Keyword-based term frequency indexing |
| **LLM Provider** | Google Gemini | Generative AI and Vision via `gemini-2.0-flash` |
| **Graph DB** | NetworkX | In-memory triple storage |
| **Frontend** | Vanilla JS / CSS | Streaming, document management, chat history |

## 🚀 Getting Started

### Prerequisites
- Docker & Docker Compose
- A [Google Gemini API Key](https://aistudio.google.com/) (Free Tier)
- *(Optional but Recommended)* NVIDIA GPU with Container Toolkit installed for 10x faster embeddings.

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/rag-pipeline-hybrid.git
   cd rag-pipeline-hybrid
   ```

2. **Configure Environment Variables**:
   Copy the example environment file and add your Gemini API Key.
   ```bash
   cp .env.example .env
   # Open .env and set GEMINI_API_KEY=your_actual_key
   ```

3. **Deploy with Docker**:
   ```bash
   docker-compose up --build -d
   ```

### Usage

**Web Interface**
Open your browser and navigate to:
`http://localhost:8080/ui`

**API Endpoints**
- `POST /ingest` - Upload documents (`multipart/form-data`)
- `POST /query` - Ask questions (`{"query": "string"}`)
- `GET /health` - Check system status and component latency

### 🔌 MCP Server

The engine can also run as a [Model Context Protocol](https://modelcontextprotocol.io) server, so MCP clients such as Claude Desktop, Claude Code and Cursor can query the documents you already ingested. It wraps the existing `hybrid_search()` and `agentic_query()` functions and changes none of the pipeline code. The tools are read-only:

| Tool | What it does |
| --- | --- |
| `search_documents(query, top_k=5)` | Dense + BM25 + graph retrieval, RRF fusion and cross-encoder reranking. Returns passages with source, page and score, plus up to 3 knowledge-graph facts. No LLM call. |
| `ask_documents(query, top_k=5)` | Cited answer from the agentic retry loop (needs `GEMINI_API_KEY`, or Ollama). |
| `list_documents()` | Names of the indexed documents. |

Ingestion and deletion are deliberately not exposed, because the API has no authentication.

**Setup** (run from the repo root, with the stack from *Getting Started* running and some documents ingested):

```bash
python3.12 -m venv .venv            # Python 3.11 or 3.12: chromadb 0.5.0 needs numpy 1.x, which has no 3.13 wheels
.venv/bin/pip install mcp           # developed and tested with mcp 2.3.0 (the 1.x FastMCP import fallback is untested)
.venv/bin/pip install "chromadb==0.5.0"   # must match the chromadb/chroma:0.5.0 server in docker-compose.yml
# ...plus the API's other dependencies (listed below)
.venv/bin/python -m backend.mcp_server
```

The ChromaDB client and server versions must match. `chromadb-client` 0.5.10 and later can't talk to the 0.5.0 server: list, search and ask fail with `ValueError: {"detail":"Not Found"}` or a configuration error.

The server uses stdio, so it normally is not started by hand. Point your MCP client at it. The server runs outside Docker, so set `CHROMA_HOST` to `localhost` (the compose file publishes ChromaDB on port 8000) and `EMBED_DEVICE` to `cpu` unless you have a GPU. It needs the same Python dependencies as the API: fastapi, pydantic-settings, structlog, tenacity, google-generativeai, ollama, sentence-transformers (with torch), rank-bm25, networkx, langchain-text-splitters, PyMuPDF, pdfplumber, python-docx, python-pptx, beautifulsoup4, pandas, openpyxl and tabulate. It also reads `data/bm25_index.pkl` and `data/knowledge_graph.pkl` from the repo, so the ingested index must be in `./data`.

Use the **absolute path of the venv's Python** in client configs. Claude Desktop does not start servers from your shell, so a bare `python` won't find the venv (or may not exist at all on macOS). The server changes into the repo folder on start and reads `.env`, so if `GEMINI_API_KEY` is already in `.env` you can leave it out of the client config and keep one copy of the key.

Claude Desktop (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "hybrid-rag": {
      "command": "/absolute/path/to/HybridRAG-Engine/.venv/bin/python",
      "args": ["/absolute/path/to/HybridRAG-Engine/backend/mcp_server.py"],
      "env": {
        "CHROMA_HOST": "localhost",
        "CHROMA_PORT": "8000",
        "EMBED_DEVICE": "cpu",
        "GEMINI_API_KEY": "your_api_key_here"
      }
    }
  }
}
```

Claude Code:

```bash
claude mcp add hybrid-rag \
  --env CHROMA_HOST=localhost --env CHROMA_PORT=8000 --env EMBED_DEVICE=cpu --env GEMINI_API_KEY=your_api_key_here \
  -- /absolute/path/to/HybridRAG-Engine/.venv/bin/python /absolute/path/to/HybridRAG-Engine/backend/mcp_server.py
claude mcp list   # should show: hybrid-rag ... ✔ Connected
```

The first query is slower because the embedding and reranker models load on first use. Logs go to stderr, since stdout carries the MCP protocol.

Run the MCP tests (they use stand-ins for ChromaDB and the models, so they need only `mcp` and `pytest`):

```bash
python -m pytest tests/test_mcp_server.py
```

## 🧪 Evaluation & Testing

This project includes a dedicated evaluation suite using the `Ragas` framework to ensure high retrieval accuracy. 

To run the automated tuner and evaluate your pipeline against the golden dataset:
```bash
docker-compose exec api python -m eval.tune
```
Results will be output to the console, detailing scores for context precision, recall, and answer faithfulness.

---
<div align="center">
  <i>Built by Prerak
    /i>
</div>
