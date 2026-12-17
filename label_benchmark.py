
import json
from pathlib import Path

from rag_pipeline import retrieve_context
from vector_store import close_database


QUESTIONS = [
    "How can RAG reduce hallucinations in large language models?",
    "What are the limitations of retrieval augmented generation?",
    "How can retrieval systems answer multi-hop research questions?",
    "How can evidence-grounded generation improve factual accuracy?",
    "What methods can detect hallucinations in LLM-generated answers?",
    "How does retrieval quality affect the performance of RAG systems?",
    "How can academic sources improve the reliability of LLM responses?",
    "What challenges occur when combining multiple research documents?",
    "How can citations be verified in AI-generated research answers?",
    "What are the future research directions for hallucination reduction?"
]


def remove_duplicate_papers(context):
    unique = []
    seen = set()

    for item in context:
        paper_id = item["paper_id"]

        if paper_id not in seen:
            seen.add(paper_id)
            unique.append(item)

    return unique


def load_existing_labels():
    path = Path("data/benchmark.json")

    if not path.exists():
        return []

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def collect_labels():
    benchmark_path = Path("data/benchmark.json")
    existing = load_existing_labels()

    labelled_questions = {
        item["question"]: item for item in existing
    }

    print("\n========== HUMAN BENCHMARK LABELING ==========")
    print("For each question, inspect the retrieved papers.")
    print("Enter relevant paper IDs separated by commas.")
    print("Press Enter if none are relevant.")
    print("Type skip to leave a question unchanged.")

    for index, question in enumerate(QUESTIONS, start=1):
        print("\n" + "=" * 55)
        print(f"Question {index}: {question}")

        print("\nRetrieving candidate papers...")
        context = retrieve_context(question, limit=20)
        candidates = remove_duplicate_papers(context)[:5]

        if not candidates:
            print("No papers retrieved for this question.")
            continue

        print("\nCandidate papers:")

        for number, item in enumerate(candidates, start=1):
            print(f"\n{number}. Paper ID: {item['paper_id']}")
            print(f"Page: {item['page']}")
            print(f"Similarity score: {item['score']}")
            print("Passage:", item["text"][:500])

        candidate_ids = {
            item["paper_id"] for item in candidates
        }

        answer = input(
            "\nEnter relevant paper IDs (comma-separated): "
        ).strip()

        if answer.lower() == "skip":
            continue

        if not answer:
            relevant_ids = []
        else:
            relevant_ids = list(dict.fromkeys(
                value.strip() for value in answer.split(",")
                if value.strip()
            ))

        invalid_ids = [
            paper_id for paper_id in relevant_ids
            if paper_id not in candidate_ids
        ]

        if invalid_ids:
            print("These IDs were not among the displayed candidates:")
            print(invalid_ids)
            print("Question skipped. You can label it again later.")
            continue

        labelled_questions[question] = {
            "question": question,
            "relevant_paper_ids": relevant_ids
        }

        print("Label saved for this question.")

    benchmark_path.parent.mkdir(parents=True, exist_ok=True)

    final_data = list(labelled_questions.values())

    with open(benchmark_path, "w", encoding="utf-8") as file:
        json.dump(final_data, file, indent=4, ensure_ascii=False)

    print("\n========== LABELING COMPLETED ==========")
    print("Total labelled questions:", len(final_data))
    print("Saved to:", benchmark_path)


if __name__ == "__main__":
    try:
        collect_labels()
    except Exception as error:
        print("\nLabeling Error:", error)
    finally:
        close_database()
