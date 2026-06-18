"""
Retrieval Pipeline — Phase 4
WHY: Encapsulates the complete query-to-results flow.
This is the hot path — every user query runs through here.
It must be fast, reliable, and return ranked, filtered results.
"""

import sys
sys.path.append("../phase2_embeddings")
sys.path.append("../phase3_vectordb")

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field


@dataclass
class RetrievalResult:
    """
    Structured result from retrieval.
    WHY a dataclass? Explicit structure prevents subtle bugs
    when passing results through the pipeline.
    """
    text: str
    source: str
    chunk_index: int
    similarity_score: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_context_string(self) -> str:
        """Format this chunk as context for the LLM prompt."""
        return f"[Source:{self.source}]\n{self.text}"


class RetrievalPipeline:
    """
    The retrieval pipeline: Query → Embedding → Search → Filter → Rank.

    Design principle: This class knows nothing about the LLM.
    Its only job is to find the most relevant chunks.
    Separation of concerns = easier testing and swapping components.
    """

    def __init__(
        self,
        embedder,          # LocalEmbedder or OpenAIEmbedder
        vector_store,      # VectorStore instance
        top_k: int = 5,
        min_similarity: float = 0.3,  # Filter out weak matches
    ):
        self.embedder = embedder
        self.vector_store = vector_store
        self.top_k = top_k
        self.min_similarity = min_similarity

    def retrieve(
        self,
        query: str,
        metadata_filter: Optional[Dict] = None,
        top_k: Optional[int] = None,
    ) -> List[RetrievalResult]:
        """
        Main retrieval function.

        Steps:
        1. Embed the query
        2. Search the vector store
        3. Filter by minimum similarity
        4. Convert to typed results
        """
        k = top_k or self.top_k

        # Step 1: Embed the query
        # WHY embed the query? The vector store works in embedding space.
        # We must convert the query to the same space as our stored chunks.
        query_embedding = self.embedder.embed_query(query)

        # Step 2: Search
        raw_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=k * 2,  # Fetch extra to account for filtering below
            filter_metadata=metadata_filter,
        )

        # Step 3: Filter weak matches
        # WHY filter? A result with similarity 0.1 is noise, not signal.
        # Injecting it into the prompt confuses the LLM.
        filtered = [
            r for r in raw_results
            if r["similarity_score"] >= self.min_similarity
        ]

        # Step 4: Deduplicate (same text from different chunk_ids)
        seen_texts = set()
        deduplicated = []
        for r in filtered:
            text_hash = hash(r["text"][:100])  # Compare first 100 chars
            if text_hash not in seen_texts:
                seen_texts.add(text_hash)
                deduplicated.append(r)

        # Step 5: Convert to typed results, limit to top_k
        results = []
        for r in deduplicated[:k]:
            results.append(RetrievalResult(
                text=r["text"],
                source=r["metadata"].get("source", "unknown"),
                chunk_index=r["metadata"].get("chunk_index", -1),
                similarity_score=r["similarity_score"],
                metadata=r["metadata"],
            ))

        return results

    def retrieve_as_context(self, query: str, **kwargs) -> str:
        """
        Convenience method: retrieve and format as a single context string.
        WHY? The LLM needs all context concatenated into one string.
        """
        results = self.retrieve(query, **kwargs)

        if not results:
            return "No relevant context found."

        # Concatenate results with separators
        # WHY separators? Helps the LLM distinguish between sources
        context_parts = []
        for i, result in enumerate(results):
            context_parts.append(
                f"--- Context{i+1} (relevance:{result.similarity_score:.2f}) ---\n"
                f"{result.to_context_string()}"
            )

        return "\n\n".join(context_parts)

    def log_retrieval(self, query: str, results: List[RetrievalResult]) -> None:
        """Log retrieval for debugging and quality monitoring."""
        print(f"\n🔍 Retrieval for: '{query}'")
        print(f"   Found{len(results)} relevant chunks")
        for r in results:
            print(f"   [{r.similarity_score:.3f}]{r.text[:80]}...")