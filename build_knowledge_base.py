
import json
import numpy as np
from pathlib import Path

from chunking import create_chunks
from embeddings import generate_embeddings


def build_knowledge_base():

    folder = Path("data/extracted_text")

    all_chunks = []

    for file_path in folder.glob("*.txt"):

        print("\nProcessing:", file_path.name)

        text = file_path.read_text(encoding="utf-8")

        chunks = create_chunks(text)

        for index, chunk in enumerate(chunks):

            all_chunks.append({
                "paper_id": file_path.stem,
                "chunk_id": index,
                "page": chunk["page"],
                "text": chunk["text"]
            })

    if not all_chunks:
        print("No extracted text found.")
        return

    texts = [chunk["text"] for chunk in all_chunks]

    print("\nGenerating embeddings...")

    vectors = generate_embeddings(texts)

    Path("data").mkdir(exist_ok=True)

    with open("data/chunks.json", "w", encoding="utf-8") as file:
        json.dump(all_chunks, file, indent=4, ensure_ascii=False)

    np.save("data/embeddings.npy", vectors)

    print("\nKnowledge base created successfully!")
    print("Total chunks:", len(all_chunks))
    print("Vector shape:", vectors.shape)


if __name__ == "__main__":
    build_knowledge_base()
