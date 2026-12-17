
import json
import math
from pathlib import Path

from sentence_transformers import CrossEncoder

from embeddings import generate_embeddings
from vector_store import search_chunks, close_database


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

RETRIEVE_LIMIT = 20
TOP_K = 5


def remove_duplicate_papers(papers):
    unique = []
    seen = set()

    for paper_id in papers:
        if paper_id not in seen:
            unique.append(paper_id)
            seen.add(paper_id)

    return unique


def calculate_recall_at_k(retrieved, relevant, k=5):
    relevant = set(relevant)

    if not relevant:
        return 0.0

    retrieved = set(retrieved[:k])

    return len(retrieved & relevant) / len(relevant)


def calculate_dcg(scores):
    total = 0.0

    for rank, score in enumerate(scores, start=1):
        total += (2 ** score - 1) / math.log2(rank + 1)

    return total


def calculate_ndcg_at_k(retrieved, relevant, k=5):
    relevant = set(relevant)

    if not relevant:
        return 0.0

    scores = [
        1 if paper_id in relevant else 0
        for paper_id in retrieved[:k]
    ]

    ideal_scores = [1] * min(k, len(relevant))

    dcg = calculate_dcg(scores)
    idcg = calculate_dcg(ideal_scores)

    return dcg / idcg if idcg else 0.0


def calculate_mrr_at_k(retrieved, relevant, k=5):
    relevant = set(relevant)

    for rank, paper_id in enumerate(retrieved[:k], start=1):
        if paper_id in relevant:
            return 1 / rank

    return 0.0


def calculate_metrics(retrieved, relevant):
    return {
        "recall_at_5": round(
            calculate_recall_at_k(retrieved, relevant, TOP_K), 4
        ),
        "ndcg_at_5": round(
            calculate_ndcg_at_k(retrieved, relevant, TOP_K), 4
        ),
        "mrr_at_5": round(
            calculate_mrr_at_k(retrieved, relevant, TOP_K), 4
        )
    }


def average_metrics(results):
    count = len(results)

    if count == 0:
        return {
            "recall_at_5": 0.0,
            "ndcg_at_5": 0.0,
            "mrr_at_5": 0.0
        }

    return {
        "recall_at_5": round(
            sum(item["recall_at_5"] for item in results) / count, 4
        ),
        "ndcg_at_5": round(
            sum(item["ndcg_at_5"] for item in results) / count, 4
        ),
        "mrr_at_5": round(
            sum(item["mrr_at_5"] for item in results) / count, 4
        )
    }


def run_comparison():

    benchmark_path = Path("data/benchmark.json")

    with open(benchmark_path, "r", encoding="utf-8") as file:
        questions = json.load(file)

    if not questions:
        print("Benchmark dataset is empty.")
        return

    print("Loading cross-encoder model...")

    reranker = CrossEncoder(MODEL_NAME)

    baseline_results = []
    reranked_results = []

    for index, item in enumerate(questions, start=1):

        question = item["question"]
        relevant_ids = item["relevant_paper_ids"]

        print(f"\nProcessing question {index}/{len(questions)}")
        print("Question:", question)

        # Step 1: Retrieve the same candidate passages
        query_vector = generate_embeddings([question])[0]

        candidates = search_chunks(
            query_vector,
            limit=RETRIEVE_LIMIT
        )

        if not candidates:
            print("No candidates found. Skipping question.")
            continue

        # Step 2: Baseline semantic ranking
        baseline_ids = remove_duplicate_papers([
            result.payload["paper_id"]
            for result in candidates
        ])

        baseline_top5 = baseline_ids[:TOP_K]

        baseline_metrics = calculate_metrics(
            baseline_top5,
            relevant_ids
        )

        # Step 3: Rerank the exact same candidate passages
        pairs = [
            (question, result.payload["text"])
            for result in candidates
        ]

        scores = reranker.predict(pairs)

        ranked_candidates = sorted(
            zip(candidates, scores),
            key=lambda pair: float(pair[1]),
            reverse=True
        )

        reranked_ids = remove_duplicate_papers([
            result.payload["paper_id"]
            for result, score in ranked_candidates
        ])

        reranked_top5 = reranked_ids[:TOP_K]

        reranked_metrics = calculate_metrics(
            reranked_top5,
            relevant_ids
        )

        # Step 4: Save per-question results
        baseline_results.append({
            "question": question,
            "retrieved_papers": baseline_top5,
            **baseline_metrics
        })

        reranked_results.append({
            "question": question,
            "retrieved_papers": reranked_top5,
            **reranked_metrics
        })

        print("\nBaseline:", baseline_top5)
        print("Baseline metrics:", baseline_metrics)

        print("\nReranked:", reranked_top5)
        print("Reranked metrics:", reranked_metrics)

    if not baseline_results:
        print("No questions could be evaluated.")
        return

    # Step 5: Calculate average metrics
    baseline_average = average_metrics(baseline_results)
    reranked_average = average_metrics(reranked_results)

    comparison = {
        "total_questions": len(baseline_results),
        "retrieval_candidates": RETRIEVE_LIMIT,
        "evaluation_cutoff": TOP_K,
        "baseline": {
            "average_metrics": baseline_average,
            "question_results": baseline_results
        },
        "reranker": {
            "average_metrics": reranked_average,
            "question_results": reranked_results
        },
        "improvement": {
            metric: round(
                reranked_average[metric] - baseline_average[metric], 4
            )
            for metric in baseline_average
        }
    }

    # Step 6: Save without overwriting previous results
    output_path = Path("data/comparison_results.json")

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(comparison, file, indent=4, ensure_ascii=False)

    # Step 7: Display final comparison
    print("\n========== FINAL COMPARISON ==========")
    print("Questions evaluated:", len(baseline_results))

    print("\nBASELINE SEMANTIC SEARCH")
    for metric, value in baseline_average.items():
        print(f"{metric}: {value}")

    print("\nSEMANTIC SEARCH + RERANKER")
    for metric, value in reranked_average.items():
        print(f"{metric}: {value}")

    print("\nIMPROVEMENT (RERANKER - BASELINE)")
    for metric, value in comparison["improvement"].items():
        print(f"{metric}: {value:+.4f}")

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    try:
        run_comparison()

    except Exception as error:
        print("\nComparison Error:", error)

    finally:
        close_database()
