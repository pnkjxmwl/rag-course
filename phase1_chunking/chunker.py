"""
Document Chunker — Phase 1
WHY: LLMs have token limits. Embedding models need focused text.
Chunking converts long documents into retrieval-ready pieces.
"""

from typing import List, Tuple
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import tiktoken


class DocumentChunker:
    """
    Splits documents into chunks optimized for embedding and retrieval.

    Design choices:
    - RecursiveCharacterTextSplitter: tries to split on paragraphs first,
      then sentences, then words. Much smarter than naive character splitting.
    - TokenTextSplitter: token-accurate, needed when you care about
      exact token counts (important for embedding model limits).
    """

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 100):
        """
        chunk_size: Max tokens per chunk.
        chunk_overlap: How many tokens to share between adjacent chunks.

        WHY these defaults?
        - 500 tokens: Focused enough for precise retrieval, large enough
          to hold a meaningful paragraph.
        - 100 tokens overlap (20%): Empirically shown to reduce boundary
          information loss.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # RecursiveCharacterTextSplitter tries these separators in order:
        # ["\n\n", "\n", " ", ""] — meaning it prefers paragraph breaks
        # over sentence breaks over word breaks. This preserves meaning.
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=self._count_tokens,  # Token-accurate sizing
            separators=["\n\n", "\n", ".", " ", ""],
        )

        # WHY tiktoken? It's the same tokenizer OpenAI models use.
        # Using character count would give inaccurate sizes.
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def _count_tokens(self, text: str) -> int:
        """Count tokens using OpenAI's tokenizer for accuracy."""
        return len(self.tokenizer.encode(text))

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Chunk a list of documents into smaller pieces.
        Each chunk inherits the metadata of its parent document
        plus its own index (for ordering/debugging).
        """
        chunks = self.splitter.split_documents(documents)

        # Add chunk index to metadata for debugging and tracing
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
            chunk.metadata["token_count"] = self._count_tokens(chunk.page_content)

        print(f"Created{len(chunks)} chunks from{len(documents)} document(s)")
        return chunks

    def analyze_chunks(self, chunks: List[Document]) -> dict:
        """
        Utility: Analyze chunk statistics to tune your chunking parameters.
        WHY: You need to verify your chunks are the right size before embedding.
        """
        token_counts = [c.metadata["token_count"] for c in chunks]
        return {
            "total_chunks": len(chunks),
            "avg_tokens": round(sum(token_counts) / len(token_counts), 1),
            "min_tokens": min(token_counts),
            "max_tokens": max(token_counts),
            "chunks_over_limit": sum(1 for t in token_counts if t > self.chunk_size),
        }