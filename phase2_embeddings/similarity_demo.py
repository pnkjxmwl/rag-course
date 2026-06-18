"""
Similarity Demo — Phase 2
WHY this file: Before building a search system, verify that your
embeddings actually capture semantic similarity correctly.
If this demo fails, your RAG won't work.
"""

import numpy as np
from embedder import LocalEmbedder


def cosine_similarity(vec_a: list, vec_b: list) -> float:
    """
    Calculate cosine similarity between two vectors.
    WHY implement manually here? To deeply understand what the
    vector DB does internally.
    Returns: float between -1.0 (opposite) and 1.0 (identical)
    """
    a = np.array(vec_a)
    b = np.array(vec_b)

    # Dot product divided by product of magnitudes
    dot_product = np.dot(a, b)
    magnitude_a = np.linalg.norm(a)
    magnitude_b = np.linalg.norm(b)

    # Guard against zero division
    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


def run_similarity_test():
    embedder = LocalEmbedder()

    # Test sentences — grouped by expected similarity
    sentences = {
        "query": "Why did the Kubernetes pod fail to start?",
        "high_similarity": [
            "The container crashed during initialization.",
            "Pod startup error: missing environment variable.",
            "OOMKilled: container exceeded memory limit.",
        ],
        "low_similarity": [
            "I enjoy hiking in the mountains on weekends.",
            "The recipe calls for two cups of flour.",
            "Paris is the capital of France.",
        ],
    }

    # Embed everything
    query_vec = embedder.embed_query(sentences["query"])

    print(f"\n📊 Similarity Test")
    print(f"Query: '{sentences['query']}'\n")

    print("HIGH SIMILARITY (should score > 0.5):")
    for text in sentences["high_similarity"]:
        vec = embedder.embed_text(text)
        score = cosine_similarity(query_vec, vec)
        status = "✅" if score > 0.5 else "❌"
        print(f"{status}{score:.4f} |{text}")

    print("\nLOW SIMILARITY (should score < 0.3):")
    for text in sentences["low_similarity"]:
        vec = embedder.embed_text(text)
        score = cosine_similarity(query_vec, vec)
        status = "✅" if score < 0.3 else "❌"
        print(f"{status}{score:.4f} |{text}")


if __name__ == "__main__":
    run_similarity_test()