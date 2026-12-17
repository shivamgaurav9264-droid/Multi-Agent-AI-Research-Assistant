
from embeddings import generate_embeddings
from vector_store import search_chunks, close_database

def search_research(question):
    try:
        query_vector = generate_embeddings([question])[0]
        results = search_chunks(query_vector, limit=5)

        print("\nRelevant Research Evidence\n")

        for result in results:
            paper = result.payload

            print("Paper:", paper["paper_id"])
            print("Page:", paper["page"])
            print("Score:", round(result.score, 4))
            print("Text:", paper["text"][:500])
            print("-" * 60)

    finally:
        close_database()


if __name__ == "__main__":
    question = input("Enter your research question: ")
    search_research(question)
