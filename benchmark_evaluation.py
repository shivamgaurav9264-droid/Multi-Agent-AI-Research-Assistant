
import json
import math
from pathlib import Path

from rag_pipeline import retrieve_context
from vector_store import close_database


def remove_duplicate_papers(paper_ids):
    unique_ids = []
    seen = set()

    for paper_id in paper_ids:
        if paper_id not in seen:
            unique_ids.append(paper_id)
            seen.add(paper_id)

    return unique_ids


def calculate_recall_at_k(retrieved_ids, relevant_ids, k=5):
    relevant = set(relevant_ids)

    if not relevant:
        return 0.0

    retrieved = set(retrieved_ids[:k])

    return len(retrieved & relevant) / len(relevant)


def calculate_dcg(scores):
    total = 0.0

    for rank, score in enumerate(scores, start=1):
        total += (2 ** score - 1) / math.log2(rank + 1)

    return total


def calculate_ndcg_at_k(retrieved_ids, relevant_ids, k=5):
    relevant = set(relevant_ids)

    if not relevant:
        return 0.0

    scores = [
        1 if paper_id in relevant else 0
        for paper_id in retrieved_ids[:k]
    ]

    ideal_scores = [1] * min(k, len(relevant))

    dcg = calculate_dcg(scores)
    idcg = calculate_dcg(ideal_scores)

    return dcg / idcg if idcg else 0.0


def calculate_mrr_at_k(retrieved_ids, relevant_ids, k=5):
    relevant = set(relevant_ids)

    for rank, paper_id in enumerate(retrieved_ids[:k], start=1):
        if paper_id in relevant:
            return 1 / rank

    return 0.0


def run_benchmark():

    benchmark_path = Path("data/benchmark.json")

    with open(benchmark_path, "r", encoding="utf-8") as file:
        questions = json.load(file)

    if not questions:
        print("Benchmark dataset is empty.")
        return

    results = []

    for index, item in enumerate(questions, start=1):

        question = item["question"]
        relevant_ids = item["relevant_paper_ids"]

        print(f"\nProcessing question {index}...")

        context = retrieve_context(question, limit=20)

        raw_ids = [
            result["paper_id"]
            for result in context
        ]

        retrieved_ids = remove_duplicate_papers(raw_ids)

        recall = calculate_recall_at_k(
            retrieved_ids, relevant_ids, 5
        )

        ndcg = calculate_ndcg_at_k(
            retrieved_ids, relevant_ids, 5
        )

        mrr = calculate_mrr_at_k(
            retrieved_ids, relevant_ids, 5
        )

        result = {
            "question": question,
            "retrieved_papers": retrieved_ids[:5],
            "relevant_papers": relevant_ids,
            "recall_at_5": round(recall, 4),
            "ndcg_at_5": round(ndcg, 4),
            "mrr_at_5": round(mrr, 4)
        }

        results.append(result)

        print("Retrieved papers:", retrieved_ids[:5])
        print("Recall@5:", round(recall, 4))
        print("nDCG@5:", round(ndcg, 4))
        print("MRR@5:", round(mrr, 4))

    count = len(results)

    summary = {
        "total_questions": count,
        "average_recall_at_5": round(
            sum(r["recall_at_5"] for r in results) / count, 4
        ),
        "average_ndcg_at_5": round(
            sum(r["ndcg_at_5"] for r in results) / count, 4
        ),
        "mean_reciprocal_rank_at_5": round(
            sum(r["mrr_at_5"] for r in results) / count, 4
        ),
        "question_results": results
    }

    output_path = Path("data/benchmark_results.json")

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4, ensure_ascii=False)

    print("\n========== FINAL BENCHMARK RESULTS ==========")
    print("Questions:", count)
    print("Average Recall@5:", summary["average_recall_at_5"])
    print("Average nDCG@5:", summary["average_ndcg_at_5"])
    print("MRR@5:", summary["mean_reciprocal_rank_at_5"])
    print("Results saved:", output_path)


if __name__ == "__main__":
    try:
        run_benchmark()
    except Exception as error:
        print("\nBenchmark Error:", error)
    finally:
        close_database()
