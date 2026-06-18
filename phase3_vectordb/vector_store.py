"""
Vector Store — Phase 3
WHY: The vector store is the "search engine" of the RAG system.
It persists embeddings and retrieves the most relevant chunks
for any given query.
"""

import sys
import os
sys.path.append("../phase1_chunking")
sys.path.append("../phase2_embeddings")

from typing import List, Dict, Any
import chromadb
from chromadb.config import Settings
from langchain_core.documents import Document


class VectorStore:
    """
    Wraps ChromaDB for persistent vector storage and retrieval.

    WHY ChromaDB for development:
    - Zero configuration, runs in-process
    - Persists to disk automatically
    - Python-native API
    - Easy to swap for Qdrant/Pinecone later
    """

    def __init__(
        self,
        collection_name: str = "rag_documents",
        persist_directory: str = "./chroma_db"
    ):
        """
        Initialize ChromaDB with persistence.
        WHY persist? Without this, you'd re-embed all documents every restart.
        That's expensive and slow.
        """
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )

        # A collection is like a table in a relational DB.
        # get_or_create: safe to call on every startup.
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            # cosine distance is standard for text embeddings
            metadata={"hnsw:space": "cosine"}
        )

        print(f"Vector store initialized: '{collection_name}' "
              f"({self.collection.count()} existing documents)")

    def add_chunks(self, chunks: List[Document]) -> None:
        """
        Add embedded chunks to the vector store.

        WHY check for embedding in metadata?
        We embedded chunks in Phase 2 and stored embeddings in metadata.
        This creates a clean separation: embedding logic is separate from storage.
        """
        # ChromaDB expects parallel lists, not objects
        ids = []
        embeddings = []
        documents = []
        metadatas = []

        for i, chunk in enumerate(chunks):
            # Ensure this chunk has been embedded
            if "embedding" not in chunk.metadata:
                raise ValueError(
                    f"Chunk{i} has no embedding. "
                    "Run embedder.embed_documents() first."
                )

            # Generate a stable, unique ID for deduplication
            # WHY stable ID? If you re-ingest, it updates instead of duplicates
            chunk_id = f"{chunk.metadata.get('source', 'unknown')}_{chunk.metadata.get('chunk_index', i)}"

            # Separate the embedding from other metadata
            # WHY? ChromaDB stores embedding and metadata separately
            embedding = chunk.metadata.pop("embedding")
            metadata = {k: v for k, v in chunk.metadata.items()
                       if isinstance(v, (str, int, float, bool))}
            # Restore embedding to metadata (non-destructive)
            chunk.metadata["embedding"] = embedding

            ids.append(chunk_id)
            embeddings.append(embedding)
            documents.append(chunk.page_content)
            metadatas.append(metadata)

        # upsert: insert if new, update if exists (idempotent)
        # WHY upsert over add? Allows safe re-ingestion without duplicates
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        print(f"✅ Stored{len(chunks)} chunks. Total:{self.collection.count()}")

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter_metadata: Dict[str, Any] = None,
    ) -> List[Dict]:
        """
        Find top-k most similar chunks to a query vector.

        top_k: How many results to return.
        WHY default 5? Balance between having enough context
        and not overwhelming the LLM with noise.

        filter_metadata: Optional filter like {"source": "runbook.pdf"}
        WHY filtering matters: In production, you might only want
        to search within a specific document type or date range.
        """
        query_params = {
            "query_embeddings": [query_embedding],
            "n_results": min(top_k, self.collection.count()),  # Can't return more than exists
            "include": ["documents", "metadatas", "distances"],
        }

        # Apply metadata filter if provided
        if filter_metadata:
            query_params["where"] = filter_metadata

        results = self.collection.query(**query_params)

        # ChromaDB returns nested lists — we flatten for clarity
        # Convert distance to similarity score (1 - distance for cosine)
        output = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            output.append({
                "text": doc,
                "metadata": meta,
                "similarity_score": round(1 - dist, 4),  # Higher = more similar
            })

        return output

    def get_stats(self) -> dict:
        """Utility: Get stats about what's stored."""
        count = self.collection.count()
        return {
            "total_chunks": count,
            "collection_name": self.collection.name,
        }