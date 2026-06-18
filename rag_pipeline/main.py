"""
CLI Entry Point — Phase 7
Allows testing the full pipeline from the command line.
"""

import sys
sys.path.insert(0, "..")

from pipeline import RAGPipeline
from config import RAGConfig


def main():
    config = RAGConfig(
        embedding_backend="local",
        llm_backend="huggingface",
        llm_model="zai-org/GLM-5.2:together",  # Change to "local" if using Ollama
        domain="DevOps",
        chunk_size=300,
    )

    pipeline = RAGPipeline(config)

    # Ingest documents
    pipeline.ingest("../phase1_chunking/test_docs/sample.txt")
    print("Chunks:", chunks)

    # Interactive CLI
    print("\n" + "="*50)
    print("🤖 DevOps RAG Assistant (type 'quit' to exit)")
    print("="*50)

    while True:
        question = input("\n❓ Ask a question: ").strip()

        if question.lower() in ["quit", "exit", "q"]:
            break

        if not question:
            continue

        print("\n🔍 Searching...")
        answer = pipeline.ask(question)

        print(f"\n💡 Answer:\n{answer.answer}")
        print(f"\n📚 Sources:{', '.join(answer.sources)}")
        print(f"⏱ Latency:{answer.latency_ms}ms | Tokens:{answer.tokens_used}")


if __name__ == "__main__":
    main()