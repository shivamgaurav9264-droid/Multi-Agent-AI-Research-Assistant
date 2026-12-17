
from sentence_transformers import CrossEncoder

from hybrid_search import (
    load_chunks,
    semantic_search,
    keyword_search,
    reciprocal_rank_fusion
)

from vector_store import close_database


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

print("Loading Cross-Encoder...")
reranker = CrossEncoder(MODEL_NAME)


def hybrid_rerank(question, top_k=5):

    # Step 1: Load research passages
    chunks = load_chunks()

    # Step 2: Retrieve using semantic search
    semantic_results = semantic_search(
        question,
        top_k=20
    )

    # Step 3: Retrieve using BM25
    keyword_results = keyword_search(
        question,
        chunks,
        top_k=20
    )

    # Step 4: Combine rankings using RRF
    fused_results = reciprocal_rank_fusion(
        semantic_results,
        keyword_results
    )

    # Keep the top 20 fused candidates for reranking
    candidates = fused_results[:20]

    if not candidates:
        print("No relevant passages found.")
        return []

    # Step 5: Prepare question-passage pairs
    pairs = [
        (question, item["text"])
        for item in candidates
    ]

    # Step 6: Calculate Cross-Encoder scores
    scores = reranker.predict(pairs)

    # Step 7: Sort by reranking score
    ranked_results = []

    for index, item in enumerate(candidates):

        result = item.copy()

        result["rerank_score"] = round(
            float(scores[index]), 4
        )

        ranked_results.append(result)

    ranked_results.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    # Step 8: Display final results
    final_results = ranked_results[:top_k]

    print("\nHYBRID SEARCH + RERANKING RESULTS\n")

    for rank, item in enumerate(final_results, start=1):

        print("Rank:", rank)
        print("Paper:", item["paper_id"])
        print("Page:", item["page"])
        print("RRF Score:", item["rrf_score"])
        print("Reranking Score:", item["rerank_score"])
        print("Text:", item["text"][:500])
        print("-" * 70)

    return final_results


if __name__ == "__main__":

    try:
        question = input("Enter your research question: ")

        hybrid_rerank(question)

    finally:
        close_database()
