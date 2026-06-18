"""
Embedder — Phase 2
WHY: Converts text chunks into numerical vectors that can be
compared by similarity. This is the bridge between text and math.

"""

from typing import List, Optional, Union
import numpy as np
from langchain_core.documents import Document


class LocalEmbedder:
    """
    Uses sentence-transformers for FREE, offline embeddings.
    WHY use this first:
    - No API key needed
    - Fast for development
    - Good enough to understand the concepts
    Production: swap for OpenAIEmbedder below.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Load the embedding model. This downloads it on first run (~90MB).
        WHY all-MiniLM-L6-v2:
        - 384 dimensions (small, fast)
        - Excellent at semantic similarity tasks
        - Industry-standard for RAG prototypes
        """
        from sentence_transformers import SentenceTransformer

        print(f"Loading embedding model:{model_name}...")
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        self.dimension = 384  # Fixed for this model

    def embed_text(self, text: str) -> List[float]:
        """
        Embed a single text string.
        WHY return List[float] not np.array?
        Most vector DBs expect plain Python lists.
        """
        # normalize_embeddings=True ensures cosine similarity
        # is equivalent to dot product (faster in many DBs)
        embedding = self.model.encode(
            text,
            normalize_embeddings=True
        )
        return embedding.tolist()

    def embed_documents(self, chunks: List[Document]) -> List[Document]:
        """
        Embed a list of Document chunks and store embeddings in metadata.
        WHY store in metadata? Keeps the embedding linked to its source text.
        """
        texts = [chunk.page_content for chunk in chunks]

        # Batch encode: much faster than calling embed_text() in a loop
        # WHY? Model processes in parallel on GPU/CPU batches
        print(f"Embedding{len(texts)} chunks...")
        embeddings = self.model.encode(
            texts,
            batch_size=32,          # Process 32 at a time
            normalize_embeddings=True,
            show_progress_bar=True  # Useful for large datasets
        )

        # Store embedding alongside the chunk
        for chunk, embedding in zip(chunks, embeddings):
            chunk.metadata["embedding"] = embedding.tolist()

        print(f"✅ Embedded{len(chunks)} chunks")
        return chunks

    def embed_query(self, query: str) -> List[float]:
        """
        Embed a user query. Same as embed_text but named separately
        WHY? Some advanced models use different encoders for
        queries vs. documents (asymmetric embedding).
        """
        return self.embed_text(query)


class OpenAIEmbedder:
    """
    Production-grade embedder using OpenAI's API.
    WHY use this in production:
    - Higher quality embeddings
    - Better cross-lingual support
    - Consistent updates from OpenAI
    Trade-off: Costs money, requires API calls.
    """

    def __init__(self, model: str = "text-embedding-3-small"):
        from openai import OpenAI
        self.client = OpenAI()  # Reads OPENAI_API_KEY from env
        self.model = model
        self.dimension = 1536  # for text-embedding-3-small

    def embed_text(self, text: str) -> List[float]:
        response = self.client.embeddings.create(
            input=text,
            model=self.model
        )
        return response.data[0].embedding

    def embed_query(self, query: str) -> List[float]:
        return self.embed_text(query)

    def embed_documents(self, chunks: List[Document]) -> List[Document]:
        """Embed in batches to respect API rate limits."""
        batch_size = 100  # OpenAI allows up to 2048 per request

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            texts = [c.page_content for c in batch]

            response = self.client.embeddings.create(
                input=texts,
                model=self.model
            )

            for chunk, emb_data in zip(batch, response.data):
                chunk.metadata["embedding"] = emb_data.embedding

            print(f"Embedded batch{i//batch_size + 1}")

        return chunks