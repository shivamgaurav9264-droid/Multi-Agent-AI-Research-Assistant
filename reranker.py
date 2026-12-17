
from sentence_transformers import CrossEncoder

from embeddings import generate_embeddings
from vector_store import search_chunks, close_database


# Load the pretrained reranking model
MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

print("Loading reranking model...")
reranker = CrossEncoder(MODEL_NAME)


def rerank_research_papers(question, retrieve_limit=20, top_k=5):

    # Step 1: Retrieve candidate passages using semantic search
    query_vector = generate_embeddings([question])[0]

    results = search_chunks(
        query_vector,
        limit=retrieve_limit
    )

    if not results:
        print("No relevant research passages found.")
        return []

    # Step 2: Prepare question-passage pairs
    pairs = []

    for result in results:
        passage = result.payload["text"]
        pairs.append((question, passage))

    # Step 3: Calculate cross-encoder relevance scores
    scores = reranker.predict(pairs)

    # Step 4: Sort passages by reranking score
    ranked_results = []

    for index, result in enumerate(results):
        paper = result.payload

        ranked_results.append({
            "paper_id": paper["paper_id"],
            "page": paper["page"],
            "original_score": round(float(result.score), 4),
            "rerank_score": round(float(scores[index]), 4),
            "text": paper["text"]
        })

    ranked_results.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    # Step 5: Display top results
    top_results = ranked_results[:top_k]

    print("\nRERANKED RESEARCH PASSAGES\n")

    for rank, item in enumerate(top_results, start=1):

        print("Rank:", rank)
        print("Paper:", item["paper_id"])
        print("Page:", item["page"])
        print("Original similarity:", item["original_score"])
        print("Reranking score:", item["rerank_score"])
        print("Text:", item["text"][:500])
        print("-" * 70)

    return top_results


if __name__ == "__main__":

    try:
        question = input("Enter your research question: ")

        rerank_research_papers(question)

    finally:
        close_database()
