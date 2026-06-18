"""
Phase 3 Test: Full ingestion and retrieval test.
This is your first end-to-end RAG mini-pipeline!
"""

import sys
sys.path.append("../phase1_chunking")
sys.path.append("../phase2_embeddings")

from document_loader import DocumentLoader
from chunker import DocumentChunker
from embedder import LocalEmbedder
from vector_store import VectorStore


def ingest_documents():
    """Ingestion pipeline: Load → Chunk → Embed → Store."""
    print("\n=== INGESTION PIPELINE ===")

    # Load
    loader = DocumentLoader()
    docs = loader.load_text("../phase1_chunking/test_docs/sample.txt")

    # Chunk
    chunker = DocumentChunker(chunk_size=200, chunk_overlap=40)
    chunks = chunker.chunk_documents(docs)

    # Embed
    embedder = LocalEmbedder()
    chunks = embedder.embed_documents(chunks)

    # Store
    store = VectorStore()
    store.add_chunks(chunks)

    return store, embedder


def query_documents(store: VectorStore, embedder: LocalEmbedder, query: str):
    """Query pipeline: Query → Embed → Search → Results."""
    print(f"\n=== QUERY: '{query}' ===")

    # Embed the query
    query_vec = embedder.embed_query(query)

    # Search
    results = store.search(query_vec, top_k=3)

    # Display results
    for i, result in enumerate(results):
        print(f"\n--- Result{i+1} (similarity:{result['similarity_score']}) ---")
        print(result["text"])
        print(f"Source:{result['metadata'].get('source', 'unknown')}")

    return results


def main():
    # Ingest once
    store, embedder = ingest_documents()

    # Test with different queries
    queries = [
        "Why did the container stop?",
        "What does OOMKilled mean?",
        "How do I debug a crash loop?",
    ]

    for query in queries:
        query_documents(store, embedder, query)


if __name__ == "__main__":
    main()