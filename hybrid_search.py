
import json
import numpy as np

from rank_bm25 import BM25Okapi
from embeddings import generate_embeddings
from vector_store import search_chunks, close_database


def load_chunks():
    with open("data/chunks.json", "r", encoding="utf-8") as file:
        return json.load(file)


def semantic_search(question, top_k=20):

    query_vector = generate_embeddings([question])[0]

    results = search_chunks(query_vector, limit=top_k)

    return [
        {
            "paper_id": result.payload["paper_id"],
            "page": result.payload["page"],
            "text": result.payload["text"],
            "score": float(result.score)
        }
        for result in results
    ]


def keyword_search(question, chunks, top_k=20):

    tokenized_corpus = [
        chunk["text"].lower().split()
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    query_tokens = question.lower().split()

    scores = bm25.get_scores(query_tokens)

    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in top_indices:

        chunk = chunks[index]

        results.append({
            "paper_id": chunk["paper_id"],
            "page": chunk["page"],
            "text": chunk["text"],
            "score": float(scores[index])
        })

    return results


def reciprocal_rank_fusion(
    semantic_results,
    keyword_results,
    k=60
):

    fused_scores = {}
    documents = {}

    # Add semantic search rankings
    for rank, item in enumerate(semantic_results, start=1):

        key = (
            item["paper_id"],
            item["page"],
            item["text"]
        )

        fused_scores[key] = fused_scores.get(key, 0) + 1 / (k + rank)
        documents[key] = item

    # Add keyword search rankings
    for rank, item in enumerate(keyword_results, start=1):

        key = (
            item["paper_id"],
            item["page"],
            item["text"]
        )

        fused_scores[key] = fused_scores.get(key, 0) + 1 / (k + rank)
        documents[key] = item

    ranked_keys = sorted(
        fused_scores,
        key=lambda key: fused_scores[key],
        reverse=True
    )

    final_results = []

    for key in ranked_keys:

        item = documents[key].copy()
        item["rrf_score"] = round(fused_scores[key], 6)

        final_results.append(item)

    return final_results


def hybrid_search(question, top_k=10):

    chunks = load_chunks()

    semantic_results = semantic_search(question, top_k=20)

    keyword_results = keyword_search(
        question,
        chunks,
        top_k=20
    )

    fused_results = reciprocal_rank_fusion(
        semantic_results,
        keyword_results
    )

    print("\nHYBRID SEARCH RESULTS\n")

    for rank, item in enumerate(fused_results[:top_k], start=1):

        print("Rank:", rank)
        print("Paper:", item["paper_id"])
        print("Page:", item["page"])
        print("RRF Score:", item["rrf_score"])
        print("Text:", item["text"][:400])
        print("-" * 60)

    return fused_results[:top_k]


if __name__ == "__main__":

    try:
        question = input("Enter your research question: ")
        hybrid_search(question)

    finally:
        close_database()
