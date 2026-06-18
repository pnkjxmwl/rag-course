# main.py (phase4_retrieval)

import sys
import os

# --- Fix imports across phases ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

sys.path.append(os.path.join(BASE_DIR, "../phase2_embeddings"))
sys.path.append(os.path.join(BASE_DIR, "../phase3_vectordb"))

from embedder import LocalEmbedder
from vector_store import VectorStore
from retrieval_pipeline import RetrievalPipeline


def main():
    # ✅ Step 1: Initialize embedder
    embedder = LocalEmbedder()

    # ✅ Step 2: Initialize vector store (auto-loads persisted DB)
    vector_store = VectorStore(
        collection_name="rag_documents",
        persist_directory=os.path.join(BASE_DIR, "../phase3_vectordb/chroma_db")
    )

    # ✅ Step 3: Debug check (VERY IMPORTANT)
    stats = vector_store.get_stats()
    print("\n📊 Vector Store Stats:", stats)

    if stats["total_chunks"] == 0:
        print("\n❌ No data found in vector DB.")
        print("👉 Run Phase 3 ingestion first (chunk → embed → store)")
        return

    # ✅ Step 4: Initialize retrieval pipeline
    pipeline = RetrievalPipeline(
        embedder=embedder,
        vector_store=vector_store,
        top_k=3,
        min_similarity=0.4
    )

    # ✅ Step 5: Query
    query = "What causes a pod to restart in a loop?"

    results = pipeline.retrieve(query)
    pipeline.log_retrieval(query, results)

    # ✅ Step 6: Format for LLM
    context = pipeline.retrieve_as_context(query)

    print("\n📄 Formatted context:\n")
    print(context)


if __name__ == "__main__":
    main()