"""
Phase 1 Test: Load and chunk a document.
Run this to verify your setup works.
"""

from document_loader import DocumentLoader
from chunker import DocumentChunker


def main():
    # Step 1: Load the document
    loader = DocumentLoader()
    documents = loader.load_text("test_docs/sample.txt")
    print(f"\n✅ Loaded{len(documents)} document(s)")
    print(f"   Preview:{documents[0].page_content[:200]}...")

    # Step 2: Chunk the document
    chunker = DocumentChunker(chunk_size=200, chunk_overlap=40)
    chunks = chunker.chunk_documents(documents)

    # Step 3: Analyze
    stats = chunker.analyze_chunks(chunks)
    print(f"\n📊 Chunk Statistics:")
    for key, value in stats.items():
        print(f"{key}:{value}")

    # Step 4: Inspect the first 3 chunks
    print(f"\n🔍 First 3 Chunks:")
    for i, chunk in enumerate(chunks[:3]):
        print(f"\n--- Chunk{i} ({chunk.metadata['token_count']} tokens) ---")
        print(chunk.page_content)
        print(f"Metadata:{chunk.metadata}")


if __name__ == "__main__":
    main()