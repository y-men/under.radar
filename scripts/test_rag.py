#!/usr/bin/env python
"""Convenience script to test the RAG pipeline from CLI."""
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
from rag.service.core import run_RAG

if __name__ == "__main__":
    print("Testing RAG pipeline...")
    print()
    
    query = "According to Seth Klarman, what is the 'margin of safety' and why is it crucial for a value investor?"
    print(f"Query: {query}")
    print()
    
    result = run_RAG(query)
    
    print("=" * 80)
    print("ANSWER:")
    print("=" * 80)
    print(result["result"])
    print()
    
    print("=" * 80)
    print("SOURCE DOCUMENTS:")
    print("=" * 80)
    for i, doc in enumerate(result["source_docs"], 1):
        print(f"\n[{i}] {doc.metadata.get('source', 'Unknown')}")
        print(f"    {doc.page_content[:200]}...")
    print()
