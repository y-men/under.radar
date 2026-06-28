"""RAG pipelines for the Under.Radar system."""

__version__ = "0.1.0"

from .service.core import run_RAG
from .ingestion import embed_documents_to_vectorstore, load_documents_from_dir

__all__ = [
    "run_RAG",
    "embed_documents_to_vectorstore",
    "load_documents_from_dir",
]

