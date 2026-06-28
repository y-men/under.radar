# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Under.Radar is an AI system for value investing analysis. It has two main components:
1. **finetune** - LoRA fine-tuning of Phi-3-mini for domain-specific Q/A (oversold stocks)
2. **rag** - Retrieval-augmented generation using LangChain, Pinecone, and GPT-4o-mini with a Streamlit chat UI

## Monorepo Structure

This is a `uv` workspace with two packages under `packages/`. Scripts in `scripts/` are the main entry points.

```
packages/finetune/   # LoRA fine-tuning pipeline (torch, transformers, peft)
packages/rag/        # RAG pipeline (langchain, pinecone, openai, streamlit)
scripts/             # Entry points: train.py, ingest.py, test_rag.py, test_setup.py
data/raw/            # Source training templates (Q/A text format)
data/processed/      # Generated HuggingFace datasets
data/rag/            # Markdown documents for vector embedding
models/              # Trained LoRA adapter outputs
notebooks/           # Jupyter notebooks for Colab training and data prep
```

## Common Commands

```bash
uv sync                                    # Install all workspace packages
uv run python scripts/train.py             # Run fine-tuning (reads .env for config)
uv run python scripts/ingest.py            # Ingest docs into Pinecone vector store
uv run python scripts/test_rag.py          # Test RAG pipeline from CLI
uv run python scripts/test_setup.py        # Verify ML environment (device, torch)
uv run streamlit run packages/rag/rag/ui/streamlit_app.py  # Launch chat UI
tensorboard --logdir models/               # View training metrics at localhost:6006
ruff check .                               # Lint
black --line-length=100 .                  # Format
```

## Environment Configuration

Copy `.env.example` to `.env`. Key variables:
- `PINECONE_API_KEY`, `PINECONE_INDEX_NAME` - Vector DB for RAG
- `OPENAI_API_KEY` - GPT-4o-mini for RAG answers
- `MODEL_ID` - Base model (default: `microsoft/Phi-3-mini-4k-instruct`)
- Training hyperparams: `NUM_EPOCHS`, `BATCH_SIZE`, `LEARNING_RATE`, `LORA_R`, `LORA_ALPHA`

## Architecture

### Finetune Package (`packages/finetune/finetune/`)

**Data pipeline** (`datasets/`): `TemplateParser` reads `### EXAMPLE` / `Q:` / `A:` format from `data/raw/` -> `DatasetBuilder` applies Phi-3 chat template and creates HuggingFace datasets with train/validation split.

**Training pipeline** (`training/`): `FineTuner` uses a fluent builder pattern:
```python
FineTuner().load_model(...).load_dataset(...).add_lora(...).configure_training(...).build().train().save()
```
Auto-detects CUDA (4-bit quantization) vs MPS/CPU (float16). LoRA trains only 0.08% of parameters (~3M of 3.8B).

### RAG Package (`packages/rag/rag/`)

- `ingestion.py` - Loads markdown from `data/rag/`, chunks, embeds with sentence-transformers, stores in Pinecone
- `service/core.py` - `run_RAG()` retrieves relevant docs from Pinecone, passes to GPT-4o-mini via LangChain
- `ui/streamlit_app.py` - Chat interface with source attribution
- `logger.py` - Internal colored logger; extend this rather than introducing new logging solutions

## Code Style

- Python 3.11+, line length 100 (ruff + black)
- Type hints required on all function signatures
- Prefer fluent/builder patterns and functional piping over config classes
- Function calls <= 120 chars on one line; otherwise break each argument to its own line
- No emojis or icons in code, comments, or output
- Minimal logging unless explicitly asked; use `{variable=}` for debug data
- Use `#` comments only (not docstrings) unless needed for external APIs, LLM agent tools, or OpenAPI
- Figlet startup banner: "Small" font, lowercase text, version in lower-right corner
- Configuration via dotenv; version stored as a variable updatable by CI/CD
- REST services must include a public `/health` endpoint returning 200

## Preferred Python Libraries

Use these before reaching for alternatives. **Flag to user** before introducing any library not on this list or not already in the codebase:
- dataclasses, Pydantic, dateutil, requests, FastAPI, FastMCP, Pandas, NumPy

## Communication Protocol

- **Explain before executing**: Always explain proposed changes and wait for explicit approval before implementing
- **Atomic actions**: Treat every file modification as a separate checkpoint - describe, execute, show result, pause for approval. Documentation files (.md) are exempt
- **Spike methodology**: Start with minimal vertical slice to prove the concept before expanding. Build minimal path -> validate end-to-end -> get feedback -> then expand
- **No unsolicited changes**: Do not change files without prior discussion. Do not implement beyond the user's question
- **Code review format**: Use GitHub-style side-by-side (green additions / red removals), or `>>>` for added lines and `<<<` for removed lines

## CI/CD

- CircleCI for CI, Terraform for deployment
- Review existing project patterns before changing shared infrastructure or common orbs