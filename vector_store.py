import uuid
from qdrant_client import QdrantClient, models

COLLECTION_NAME = "research_papers_v2"
_client = None


def get_client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(path="data/qdrant_db")
    return _client


def create_collection():
    client = get_client()
    if client.collection_exists(COLLECTION_NAME):
        print("Collection already exists.")
        return

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=384,
            distance=models.Distance.COSINE
        )
    )
    print("New Qdrant collection created successfully.")


def store_chunks(chunks, embeddings):
    if len(chunks) != len(embeddings):
        raise ValueError("Chunk and embedding counts do not match.")

    client = get_client()
    points = []

    for index, chunk in enumerate(chunks):
        unique_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_DNS,
                f"{chunk['paper_id']}_{chunk['chunk_id']}"
            )
        )
        points.append(
            models.PointStruct(
                id=unique_id,
                vector=embeddings[index].tolist(),
                payload={
                    "paper_id": chunk["paper_id"],
                    "chunk_id": chunk["chunk_id"],
                    "page": chunk["page"],
                    "text": chunk["text"]
                }
            )
        )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
        wait=True
    )
    print("Research chunks stored successfully.")


def search_chunks(query_vector, limit=5):
    client = get_client()
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector.tolist(),
        limit=limit,
        with_payload=True
    ).points

    return results


def close_database():
    global _client
    if _client is not None:
        _client.close()
        _client = None