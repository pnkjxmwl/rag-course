"""
RAG Pipeline — Phase 7
WHY: The pipeline orchestrates all components.
It provides a simple interface: ingest(docs) and ask(question).
Internally, it wires together loading, chunking, embedding,
storage, retrieval, prompting, and LLM generation.
"""

import sys
sys.path.insert(0, "..")

from typing import List, Optional
from dataclasses import dataclass

from phase1_chunking.document_loader import DocumentLoader
from phase1_chunking.chunker import DocumentChunker
from phase2_embeddings.embedder import LocalEmbedder, OpenAIEmbedder
from phase3_vectordb.vector_store import VectorStore
from phase4_retrieval.retrieval_pipeline import RetrievalPipeline, RetrievalResult
from phase5_prompts.prompt_builder import PromptBuilder
from phase6_llm.llm_client import (
    HuggingFaceLLMClient,
    LLMResponse,
)
from config import RAGConfig


@dataclass
class RAGAnswer:
    """Complete answer with traceability information."""
    question: str
    answer: str
    sources: List[str]
    retrieved_chunks: List[RetrievalResult]
    tokens_used: int
    latency_ms: float


class RAGPipeline:
    """
    The complete RAG pipeline.

    Usage:
        pipeline = RAGPipeline()
        pipeline.ingest("docs/runbook.pdf")
        answer = pipeline.ask("Why did the pod fail?")
        print(answer.answer)
    """

    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or RAGConfig.from_env()

        # Initialize components
        self._setup_embedder()
        self._setup_vector_store()
        self._setup_retrieval()
        self._setup_generation()

        print("✅ RAG Pipeline initialized")

    def _setup_embedder(self):
        """Initialize the appropriate embedder based on config."""
        if self.config.embedding_backend == "openai":
            self.embedder = OpenAIEmbedder()
        else:
            self.embedder = LocalEmbedder(self.config.embedding_model)

    def _setup_vector_store(self):
        """Initialize the vector database."""
        self.vector_store = VectorStore(
            collection_name=self.config.collection_name,
            persist_directory=self.config.vector_db_path,
        )

    def _setup_retrieval(self):
        """Initialize the retrieval pipeline."""
        self.retrieval = RetrievalPipeline(
            embedder=self.embedder,
            vector_store=self.vector_store,
            top_k=self.config.top_k,
            min_similarity=self.config.min_similarity,
        )

    def _setup_generation(self):
        """Initialize the LLM client and prompt builder."""
        if self.config.llm_backend == "openai":
            self.llm = OpenAILLMClient(
                model=self.config.llm_model,
                temperature=self.config.llm_temperature,
            )

        elif self.config.llm_backend == "huggingface":
            self.llm = HuggingFaceLLMClient(
                model=self.config.llm_model,
                temperature=self.config.llm_temperature,
            )

        else:
            self.llm = LocalLLMClient()

        self.prompt_builder = PromptBuilder(domain=self.config.domain)

    # ─────────────────────────────────────────────
    # INGESTION PIPELINE
    # ─────────────────────────────────────────────

    def ingest(self, file_path: str) -> int:
        """
        Full ingestion pipeline: file → chunks → embeddings → vector DB.
        Returns the number of chunks ingested.
        """
        print(f"\n📥 Ingesting:{file_path}")

        # Load
        loader = DocumentLoader()
        if file_path.endswith(".pdf"):
            docs = loader.load_pdf(file_path)
        else:
            docs = loader.load_text(file_path)

        # Chunk
        chunker = DocumentChunker(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        chunks = chunker.chunk_documents(docs)

        # Embed
        chunks = self.embedder.embed_documents(chunks)

        # Store
        self.vector_store.add_chunks(chunks)

        print(f"✅ Ingested{len(chunks)} chunks from{file_path}")
        return len(chunks)

    def ingest_directory(self, dir_path: str) -> int:
        """Ingest all supported files from a directory."""
        from pathlib import Path

        total = 0
        for file_path in Path(dir_path).rglob("*"):
            if file_path.suffix in [".txt", ".pdf", ".md"]:
                total += self.ingest(str(file_path))

        print(f"✅ Total:{total} chunks ingested from{dir_path}")
        return total

    # ─────────────────────────────────────────────
    # QUERY PIPELINE
    # ─────────────────────────────────────────────

    def ask(
        self,
        question: str,
        metadata_filter: Optional[dict] = None,
    ) -> RAGAnswer:
        """
        Full query pipeline: question → retrieval → prompt → LLM → answer.

        This is the hot path. Every user query goes through here.
        """
        import time
        start = time.time()

        # Step 1: Retrieve relevant chunks
        chunks = self.retrieval.retrieve(
            query=question,
            metadata_filter=metadata_filter,
        )

        print("Retrieved chunks:", len(chunks))

        if not chunks:
            return RAGAnswer(
                question=question,
                answer="I couldn't find relevant information to answer your question.",
                sources=[],
                retrieved_chunks=[],
                tokens_used=0,
                latency_ms=round((time.time() - start) * 1000, 2),
            )

        # Step 2: Format context
        context = self.retrieval.retrieve_as_context(question)

        # Step 3: Build prompt
        prompt = self.prompt_builder.build(question, context)

        # Step 4: Generate answer
        response = self.llm.generate(prompt.to_messages())

        total_latency = round((time.time() - start) * 1000, 2)

        # Step 5: Return structured answer with traceability
        return RAGAnswer(
            question=question,
            answer=response.content,
            sources=list({c.source for c in chunks}),
            retrieved_chunks=chunks,
            tokens_used=response.total_tokens,
            latency_ms=total_latency,
        )