import json
import re
import time
import numpy as np
from pathlib import Path

from paper_search import search_papers
from pdf_downloader import download_pdf
from pdf_extractor import extract_pdf_text, save_extracted_text
from chunking import create_chunks
from embeddings import generate_embeddings
from vector_store import create_collection, store_chunks, close_database

TOPICS = [
    "multi agent LLM reasoning evaluation",
    "agentic RAG vector retrieval",
    "citation verification factuality LLM",
    "knowledge graph retrieval augmented generation"
]

TARGET_NEW_PAPERS = 20
METADATA_PATH = Path("data/papers_metadata.json")
CHUNKS_PATH = Path("data/chunks.json")
EMBEDDINGS_PATH = Path("data/embeddings.npy")


def extract_arxiv_id(url: str) -> str:
    match = re.search(r"abs/(.+)$", url.strip())
    return match.group(1) if match else url.rstrip("/").split("/")[-1]


def strip_version(paper_id: str) -> str:
    return re.sub(r"v\d+$", "", paper_id)


def load_existing_data():
    if CHUNKS_PATH.exists():
        chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    else:
        chunks = []

    if EMBEDDINGS_PATH.exists():
        embeddings = np.load(EMBEDDINGS_PATH)
    else:
        embeddings = np.empty((0, 384), dtype=np.float32)

    if METADATA_PATH.exists():
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    else:
        metadata = {}

    existing_base_ids = {strip_version(c["paper_id"]) for c in chunks}
    return chunks, embeddings, metadata, existing_base_ids


def collect_and_ingest():
    all_chunks, all_embeddings, metadata, existing_base_ids = load_existing_data()
    print(f"Starting with {len(existing_base_ids)} existing papers ({len(all_chunks)} chunks).")

    candidates = []
    seen_in_run = set(existing_base_ids)

    for topic in TOPICS:
        print(f"\nSearching arXiv for: '{topic}'...")
        results = search_papers(topic, max_results=10)
        for paper in results:
            paper_id = extract_arxiv_id(paper["url"])
            base_id = strip_version(paper_id)

            if base_id in seen_in_run:
                continue

            seen_in_run.add(base_id)
            paper["paper_id"] = paper_id
            candidates.append(paper)

            if len(candidates) >= TARGET_NEW_PAPERS:
                break
        if len(candidates) >= TARGET_NEW_PAPERS:
            break
        time.sleep(3)

    print(f"\nFound {len(candidates)} unique new papers to download.")

    new_chunks = []
    successfully_added = 0

    for paper in candidates:
        pid = paper["paper_id"]
        try:
            print(f"\n--- Processing {pid}: {paper['title'][:60]}... ---")
            pdf_path = download_pdf(pid)
            pages = extract_pdf_text(pdf_path)
            save_extracted_text(pid, pages)

            txt_path = Path("data/extracted_text") / f"{pid.replace('/', '_')}.txt"
            raw_text = txt_path.read_text(encoding="utf-8")
            paper_chunks = create_chunks(raw_text)

            if not paper_chunks:
                print(f"Skipping {pid}: no text chunks extracted.")
                continue

            for idx, ch in enumerate(paper_chunks):
                new_chunks.append({
                    "paper_id": pid,
                    "chunk_id": idx,
                    "page": ch["page"],
                    "text": ch["text"]
                })

            metadata[pid] = paper
            successfully_added += 1
            time.sleep(3)

        except Exception as e:
            print(f"Failed to process {pid}: {e}")

    if not new_chunks:
        print("\nNo new chunks were generated.")
        return

    print(f"\nGenerating embeddings for {len(new_chunks)} new chunks...")
    new_texts = [c["text"] for c in new_chunks]
    new_vectors = generate_embeddings(new_texts)

    updated_chunks = all_chunks + new_chunks
    if all_embeddings.size == 0:
        updated_embeddings = new_vectors
    else:
        updated_embeddings = np.vstack([all_embeddings, new_vectors])

    Path("data").mkdir(exist_ok=True)
    CHUNKS_PATH.write_text(json.dumps(updated_chunks, indent=4, ensure_ascii=False), encoding="utf-8")
    np.save(EMBEDDINGS_PATH, updated_embeddings)
    METADATA_PATH.write_text(json.dumps(metadata, indent=4, ensure_ascii=False), encoding="utf-8")

    try:
        create_collection()
        store_chunks(new_chunks, new_vectors)
    finally:
        close_database()

    print("\n=== Expansion Complete ===")
    print(f"New papers added: {successfully_added}")
    print(f"Total unique papers: {len({c['paper_id'] for c in updated_chunks})}")
    print(f"Total chunks in dataset: {len(updated_chunks)}")


if __name__ == "__main__":
    collect_and_ingest()