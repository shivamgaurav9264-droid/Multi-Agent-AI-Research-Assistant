import json
import numpy as np

from vector_store import (
    create_collection,
    store_chunks,
    close_database
)

def build_qdrant():
    try:
        with open("data/chunks.json", encoding="utf-8") as file:
            chunks = json.load(file)

        embeddings = np.load("data/embeddings.npy")

        if len(chunks) != len(embeddings):
            raise ValueError("Chunk and embedding counts do not match.")

        create_collection()
        store_chunks(chunks, embeddings)

        print("\nKnowledge base successfully stored in Qdrant!")

    finally:
        close_database()


if __name__ == "__main__":
    build_qdrant()