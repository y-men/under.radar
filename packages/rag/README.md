# rag

RAG (retrieval-augmented generation) package for the Under.Radar system.

This package provides document ingestion, embedding, retrieval, and question-answering capabilities using LangChain, Pinecone, and OpenAI.

## Features

- **Document Ingestion**: Load and process markdown documents into vector embeddings
- **Pinecone Integration**: Store and retrieve embeddings from Pinecone vector database
- **RAG Pipeline**: Question-answering with source attribution using OpenAI GPT-4o-mini
- **Streamlit UI**: Interactive chat interface for querying your knowledge base
- **HuggingFace Embeddings**: Uses `sentence-transformers/all-MiniLM-L6-v2` for efficient embeddings

## Prerequisites

- Python 3.11+
- [`uv`](https://docs.astral.sh/uv/) installed
- API keys for:
  - **Pinecone** (`PINECONE_API_KEY`)
  - **OpenAI** (`OPENAI_API_KEY`)
  - (Optional) **Tavily** (`TAVILY_API_KEY`) for future scraping tools

## Installation

From the workspace root:

```bash
cd ~/GitHub/under-radar
uv sync
```

This installs the `rag` package along with all dependencies.

## Environment Setup

Create a `.env` file in the workspace root with your API keys:

```bash
# Copy the example file
cp .env.example .env

# Edit with your actual keys
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX_NAME=ur-content-docs
OPENAI_API_KEY=your_openai_api_key_here
```

## Usage

### 1. Prepare Your Data

Place markdown files in `data/rag/` at the workspace root:

```bash
cd ~/GitHub/under-radar
ls data/rag/
# Should show your .md files
```

The package comes with two value investing books already copied:
- `Margin of Safety` by Seth Klarman
- `The Art of Value Investing` by John Heins & Whitney Tilson

### 2. Ingest Documents

Run the ingestion script to embed and index your documents:

```bash
cd ~/GitHub/under-radar
uv run python packages/rag/scripts/ingest.py
```

This will:
- Load all `*.md` files from `data/rag/`
- Split them into chunks (1000 chars with 200 char overlap)
- Create embeddings using HuggingFace `all-MiniLM-L6-v2`
- Store embeddings in Pinecone index (creates index if it doesn't exist)

### 3. Test the RAG Pipeline (CLI)

Run a test query from the command line:

```bash
cd ~/GitHub/under-radar
uv run python packages/rag/scripts/test_rag.py
```

This will:
- Connect to your Pinecone index
- Run a sample question about value investing
- Print the answer and source documents

### 4. Run the Streamlit UI

Launch the interactive chat interface:

```bash
cd ~/GitHub/under-radar
uv run streamlit run packages/rag/rag/ui/streamlit_app.py
```

Then open your browser to `http://localhost:8501`.

The UI provides:
- Chat-style interface with history
- Source attribution (shows which documents were used)
- Truncated content preview in a table

## Programmatic Usage

You can also use the RAG package in your own Python code:

```python
from rag import run_RAG, embed_documents_to_vectorstore, load_documents_from_dir

# Ingest documents
embed_documents_to_vectorstore()

# Query the RAG system
result = run_RAG("What is the margin of safety?")
print(result["result"])  # The answer
print(result["source_docs"])  # List of source documents
```

## Project Structure

```
packages/rag/
├── rag/
│   ├── __init__.py           # Package exports
│   ├── logger.py             # Colored logging
│   ├── ingestion.py          # Document loading & embedding
│   ├── service/
│   │   ├── __init__.py
│   │   └── core.py           # run_RAG function
│   ├── ui/
│   │   ├── __init__.py
│   │   └── streamlit_app.py  # Streamlit chat interface
│   └── tools/
│       └── __init__.py
├── scripts/
│   ├── ingest.py             # Convenience script for ingestion
│   └── test_rag.py           # CLI test script
├── resources/                # ASCII art for branding
├── pyproject.toml            # Package dependencies
└── README.md                 # This file
```

## Configuration

### Data Directory

By default, the package looks for markdown files in `workspace_root/data/rag/`.

You can override this by passing a `data_dir` parameter:

```python
from pathlib import Path
from rag import embed_documents_to_vectorstore

embed_documents_to_vectorstore(data_dir=Path("/custom/path/to/data"))
```

### Pinecone Index

The default index name is `ur-content-docs`. Change it via environment variable:

```bash
PINECONE_INDEX_NAME=my-custom-index
```

### Embedding Model

The package uses `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions).

To use a different model, edit `rag/ingestion.py` and `rag/service/core.py`.

### Pinecone Browser Access

You can view and manage your Pinecone index via the web browser:

1. **Login**: Go to [Pinecone Console](https://app.pinecone.io/) and sign in with your Google account
2. **View Index**: Navigate to your `ur-content-docs` index at:
   ```
   https://app.pinecone.io/organizations/-OSjAfu3cxyMySbwwpLx/projects/c9363f88-5709-49c3-bbd5-79a6f2091a25/indexes/ur-content-docs/browser
   ```
3. **Features**:
   - View index statistics (number of vectors, dimensions, etc.)
   - Query vectors directly from the browser
   - Monitor index usage and performance
   - Manage index settings

This is useful for:
- Verifying documents were successfully ingested
- Debugging retrieval issues
- Monitoring index size and costs

## Troubleshooting

### "No markdown files found"

- Check that files exist in `data/rag/`
- Ensure files have `.md` extension

### "Pinecone API key not found"

- Verify `.env` file exists in workspace root
- Check that `PINECONE_API_KEY` is set correctly

### "OpenAI API error"

- Verify `OPENAI_API_KEY` is set in `.env`
- Check your OpenAI account has credits

### Import errors

- Run `uv sync` from workspace root to install dependencies
- Ensure you're running scripts with `uv run` prefix

## Next Steps

- Add more markdown documents to `data/rag/`
- Customize the RAG prompt in `service/core.py`
- Integrate with the `finetune` package for domain-specific models
- Add FastAPI endpoints for production deployment


