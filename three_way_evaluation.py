
import json
import numpy as np
from sentence_transformers import CrossEncoder

from embeddings import generate_embeddings
from vector_store import search_chunks, close_database
from hybrid_search import (
    load_chunks,
    keyword_search,
    reciprocal_rank_fusion
)


# -------------------------------
# Configuration
# -------------------------------

TOP_K = 5
CANDIDATE_LIMIT = 20

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


# -------------------------------
# Load evaluation data
# -------------------------------

def load_benchmark():

    with open("data/benchmark.json", "r", encoding="utf-8") as file:
        return json.load(file)


# -------------------------------
# Remove duplicate papers
# -------------------------------

def unique_papers(results):

    seen = set()
    final_results = []

    for item in results:

        paper_id = item["paper_id"]

        if paper_id not in seen:
            seen.add(paper_id)
            final_results.append(paper_id)

    return final_results


# -------------------------------
# Rerank passages
# -------------------------------

def rerank_results(question, results, model):

    if not results:
        return []

    pairs = [
        (question, item["text"])
        for item in results
    ]

    scores = model.predict(pairs)

    ranked_results = []

    for item, score in zip(results, scores):

        new_item = item.copy()
        new_item["rerank_score"] = float(score)

        ranked_results.append(new_item)

    ranked_results.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    return ranked_results


# -------------------------------
# Evaluation metrics
# -------------------------------

def calculate_metrics(ranked_papers, relevant_papers):

    relevant_set = set(relevant_papers)

    top_results = ranked_papers[:TOP_K]

    relevant_retrieved = [
        paper for paper in top_results
        if paper in relevant_set
    ]

    # Recall@5
    recall = (
        len(set(relevant_retrieved)) / len(relevant_set)
        if relevant_set else 0
    )

    # Reciprocal Rank
    reciprocal_rank = 0

    for rank, paper in enumerate(top_results, start=1):

        if paper in relevant_set:
            reciprocal_rank = 1 / rank
            break

    # nDCG@5
    dcg = 0

    for rank, paper in enumerate(top_results, start=1):

        if paper in relevant_set:
            dcg += 1 / np.log2(rank + 1)

    ideal_relevant = min(TOP_K, len(relevant_set))

    idcg = sum(
        1 / np.log2(rank + 1)
        for rank in range(1, ideal_relevant + 1)
    )

    ndcg = dcg / idcg if idcg else 0

    return {
        "recall_at_5": round(recall, 4),
        "ndcg_at_5": round(ndcg, 4),
        "mrr_at_5": round(reciprocal_rank, 4)
    }


# -------------------------------
# Main evaluation
# -------------------------------

def main():

    benchmark = load_benchmark()
    chunks = load_chunks()

    print("Loading Cross-Encoder...")

    model = CrossEncoder(MODEL_NAME)

    all_results = {
        "semantic_search": [],
        "semantic_reranker": [],
        "hybrid_reranker": []
    }

    try:

        for index, item in enumerate(benchmark, start=1):

            question = item["question"]
            relevant_papers = item["relevant_paper_ids"]

            print("\n" + "=" * 65)
            print(f"QUESTION {index}: {question}")
            print("=" * 65)

            # Get semantic candidates once
            query_vector = generate_embeddings([question])[0]

            semantic_results = search_chunks(
                query_vector,
                limit=CANDIDATE_LIMIT
            )

            semantic_candidates = [
                {
                    "paper_id": result.payload["paper_id"],
                    "page": result.payload["page"],
                    "text": result.payload["text"],
                    "score": float(result.score)
                }
                for result in semantic_results
            ]

            # METHOD 1: Semantic Search
            semantic_ranked = unique_papers(
                semantic_candidates
            )

            semantic_metrics = calculate_metrics(
                semantic_ranked,
                relevant_papers
            )

            # METHOD 2: Semantic Search + Reranker
            semantic_reranked = rerank_results(
                question,
                semantic_candidates,
                model
            )

            semantic_reranked_papers = unique_papers(
                semantic_reranked
            )

            semantic_reranker_metrics = calculate_metrics(
                semantic_reranked_papers,
                relevant_papers
            )

            # METHOD 3: Hybrid Search + Reranker
            keyword_results = keyword_search(
                question,
                chunks,
                top_k=CANDIDATE_LIMIT
            )

            fused_results = reciprocal_rank_fusion(
                semantic_candidates,
                keyword_results
            )

            # Keep the same passage candidate limit
            hybrid_candidates = fused_results[:CANDIDATE_LIMIT]

            hybrid_reranked = rerank_results(
                question,
                hybrid_candidates,
                model
            )

            hybrid_ranked_papers = unique_papers(
                hybrid_reranked
            )

            hybrid_metrics = calculate_metrics(
                hybrid_ranked_papers,
                relevant_papers
            )

            # Save metrics
            all_results["semantic_search"].append(
                semantic_metrics
            )

            all_results["semantic_reranker"].append(
                semantic_reranker_metrics
            )

            all_results["hybrid_reranker"].append(
                hybrid_metrics
            )

            # Display results
            print("\nSemantic Search:")
            print(semantic_metrics)

            print("\nSemantic Search + Reranker:")
            print(semantic_reranker_metrics)

            print("\nHybrid Search + Reranker:")
            print(hybrid_metrics)

        # -------------------------------
        # Calculate average results
        # -------------------------------

        final_results = {}

        for method, question_results in all_results.items():

            final_results[method] = {
                metric: round(
                    float(np.mean([
                        result[metric]
                        for result in question_results
                    ])),
                    4
                )
                for metric in [
                    "recall_at_5",
                    "ndcg_at_5",
                    "mrr_at_5"
                ]
            }

        # -------------------------------
        # Display final comparison
        # -------------------------------

        print("\n\n")
        print("=" * 70)
        print("FINAL THREE-WAY RETRIEVAL COMPARISON")
        print("=" * 70)

        for method, metrics in final_results.items():

            print(f"\n{method.upper()}")

            for metric, value in metrics.items():
                print(f"{metric}: {value}")

        # -------------------------------
        # Calculate improvements
        # -------------------------------

        baseline = final_results["semantic_search"]

        print("\n\nIMPROVEMENT OVER SEMANTIC SEARCH")

        for method in [
            "semantic_reranker",
            "hybrid_reranker"
        ]:

            print(f"\n{method.upper()}")

            for metric in baseline:

                improvement = (
                    final_results[method][metric]
                    - baseline[metric]
                )

                print(f"{metric}: {improvement:+.4f}")

        # Save results
        output = {
            "number_of_questions": len(benchmark),
            "candidate_limit": CANDIDATE_LIMIT,
            "evaluation_metrics": final_results,
            "per_question_results": all_results
        }

        with open(
            "data/three_way_comparison.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(output, file, indent=4)

        print("\nResults saved to:")
        print("data/three_way_comparison.json")

    finally:
        close_database()


if __name__ == "__main__":
    main()
