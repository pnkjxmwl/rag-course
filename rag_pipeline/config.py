"""
Configuration — Phase 7
WHY: Centralize all configuration.
Never hardcode values in production code.
Use environment variables for secrets, config files for settings.
"""

import os
from dataclasses import dataclass


@dataclass
class RAGConfig:
    # Embedding
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_backend: str = "local"  # "local" or "openai"

    # Chunking
    chunk_size: int = 500
    chunk_overlap: int = 100

    # Retrieval
    top_k: int = 5
    min_similarity: float = 0.0

    # Vector DB
    vector_db_path: str = "./chroma_db"
    collection_name: str = "rag_documents"

    # LLM
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 1000
    llm_backend: str = "huggingface"  # "openai" or "local"

    # Domain
    domain: str = "technical"

    @classmethod
    def from_env(cls) -> "RAGConfig":
        """Load config from environment variables."""
        return cls(
            embedding_backend=os.getenv("EMBEDDING_BACKEND", "local"),
            llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            llm_backend=os.getenv("LLM_BACKEND", "openai"),
            domain=os.getenv("RAG_DOMAIN", "technical"),
        )