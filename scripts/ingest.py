#!/usr/bin/env python
"""Convenience script to run data ingestion."""

import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from rag.ingestion import embed_documents_to_vectorstore

if __name__ == "__main__":
    print("Starting data ingestion...")
    embed_documents_to_vectorstore()
    print("Data ingestion complete!")
