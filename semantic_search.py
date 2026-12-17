
import json
import numpy as np

from embeddings import generate_embeddings


def search_research_papers(question, top_k=5):

    with open("data/chunks.json", encoding="utf-8") as file:
        chunks = json.load(file)

    vectors = np.load("data/embeddings.npy")

    query_vector = generate_embeddings([question])[0]

    scores = np.dot(vectors, query_vector)

    top_indices = np.argsort(scores)[::-1][:top_k]

    print("\nRelevant Research Passages\n")

    for index in top_indices:

        result = chunks[index]

        print("Paper:", result["paper_id"])
        print("Page:", result["page"])
        print("Similarity:", round(float(scores[index]), 4))
        print("Text:", result["text"][:500])
        print("-" * 60)


if __name__ == "__main__":

    question = input("Enter your research question: ")

    search_research_papers(question)
