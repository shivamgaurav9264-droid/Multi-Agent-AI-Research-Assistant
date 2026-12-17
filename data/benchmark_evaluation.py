
import json
from pathlib import Path

from rag_pipeline import retrieve_context


def calculate_recall_at_k(retrieved_ids, relevant_ids):
    if not relevant_ids:
        return 0.0

    relevant_found = set(retrieved_ids) & set(relevant_ids)

    return round(
        len(relevant_found) / len(set(relevant_ids)),
        4
    )


def run_benchmark():
    benchmark_path = Path("data/benchmark.json")

    with open(benchmark_path, "r", encoding="utf-8") as file:
        questions = json.load(file)

    total_recall = 0

    print("\n========== RESEARCH BENCHMARK ==========")

    for index, item in enumerate(questions, start=1):
        question = item["question"]
        relevant_ids = item["relevant_paper_ids"]

        context = retrieve_context(question, limit=5)

        retrieved_ids = [
            result["paper_id"] for result in context
        ]

        recall = calculate_recall_at_k(
            retrieved_ids,
            relevant_ids
        )

        total_recall += recall

        print(f"\nQuestion {index}: {question}")
        print("Relevant papers:", relevant_ids)
        print("Retrieved papers:", retrieved_ids)
        print("Recall@5:", recall)

    average_recall = total_recall / len(questions)

    print("\n========== FINAL RESULTS ==========")
    print("Average Recall@5:", round(average_recall, 4))


if __name__ == "__main__":
    try:
        run_benchmark()
    finally:
        from vector_store import close_database
        close_database()
