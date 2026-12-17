import json
import math
import os
import re
import time
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import CrossEncoder

from embeddings import generate_embeddings
from vector_store import create_collection, store_chunks, search_chunks, close_database
from hybrid_search import (
    load_chunks,
    keyword_search,
    reciprocal_rank_fusion
)
from paper_search import search_papers
from pdf_downloader import download_pdf
from pdf_extractor import extract_pdf_text, save_extracted_text
from chunking import create_chunks
from verification_agent import verify_answer
from citation_validator import validate_verification
from analysis_agent import compare_research_papers
from gap_detection_agent import detect_research_gaps
from report_agent import generate_research_report
from knowledge_graph_agent import build_knowledge_graph
from evaluation_agent import evaluate_retrieval, evaluate_citations

load_dotenv(override=True)

MODEL_NAME = "openai/gpt-oss-20b"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_reranker = None
_cached_chunks = None


def get_reranker():
    global _reranker
    if _reranker is None:
        print("Loading Cross-Encoder reranker...")
        _reranker = CrossEncoder(RERANKER_MODEL_NAME)
    return _reranker


def get_chunks():
    global _cached_chunks
    if _cached_chunks is None:
        _cached_chunks = load_chunks()
    return _cached_chunks


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


def retrieve_context(question, limit=10, candidate_limit=25):
    chunks = get_chunks()

    # 1. Dense semantic search via Qdrant
    query_vector = generate_embeddings([question])[0]
    semantic_results = search_chunks(query_vector, limit=candidate_limit)

    semantic_candidates = [
        {
            "paper_id": res.payload["paper_id"],
            "page": res.payload["page"],
            "text": res.payload["text"],
            "semantic_score": float(res.score)
        }
        for res in semantic_results
    ]

    # 2. Sparse BM25 keyword search
    keyword_results = keyword_search(
        question,
        chunks,
        top_k=candidate_limit
    )

    # 3. Reciprocal Rank Fusion (RRF)
    fused_results = reciprocal_rank_fusion(
        semantic_candidates,
        keyword_results
    )
    candidates = fused_results[:candidate_limit]

    if not candidates:
        return []

    # 4. Cross-Encoder reranking
    reranker = get_reranker()
    pairs = [(question, item["text"]) for item in candidates]
    raw_scores = reranker.predict(pairs)

    ranked_context = []
    for item, raw_score in zip(candidates, raw_scores):
        logit = float(raw_score)
        ranked_context.append({
            "paper_id": item["paper_id"],
            "page": item["page"],
            "score": round(sigmoid(logit), 4),
            "rerank_score": round(logit, 4),
            "rrf_score": round(float(item.get("rrf_score", 0.0)), 4),
            "text": item["text"]
        })

    ranked_context.sort(key=lambda x: x["rerank_score"], reverse=True)
    return ranked_context[:limit]


def ingest_arxiv_topic(topic: str, max_papers: int = 5):
    """Searches arXiv, skips duplicates, downloads PDFs, chunks, embeds, and upserts to Qdrant."""
    global _cached_chunks

    chunks_path = Path("data/chunks.json")
    embeddings_path = Path("data/embeddings.npy")
    metadata_path = Path("data/papers_metadata.json")

    all_chunks = json.loads(chunks_path.read_text(encoding="utf-8")) if chunks_path.exists() else []
    all_embeddings = np.load(embeddings_path) if embeddings_path.exists() else np.empty((0, 384), dtype=np.float32)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}

    existing_base_ids = {re.sub(r"v\d+$", "", c["paper_id"]) for c in all_chunks}

    print(f"\nSearching arXiv for: '{topic}'...")
    results = search_papers(topic, max_results=max_papers * 2)

    candidates = []
    for paper in results:
        match = re.search(r"abs/(.+)$", paper["url"].strip())
        pid = match.group(1) if match else paper["url"].rstrip("/").split("/")[-1]
        base_id = re.sub(r"v\d+$", "", pid)
        if base_id not in existing_base_ids:
            existing_base_ids.add(base_id)
            paper["paper_id"] = pid
            candidates.append(paper)
        if len(candidates) >= max_papers:
            break

    if not candidates:
        print("No new papers found (all top results are already in your knowledge base).")
        return

    new_chunks = []
    added_papers = 0

    for paper in candidates:
        pid = paper["paper_id"]
        try:
            print(f"\nDownloading & extracting {pid}: {paper['title'][:65]}...")
            pdf_path = download_pdf(pid)
            pages = extract_pdf_text(pdf_path)
            save_extracted_text(pid, pages)

            txt_path = Path("data/extracted_text") / f"{pid.replace('/', '_')}.txt"
            paper_chunks = create_chunks(txt_path.read_text(encoding="utf-8"))
            for idx, ch in enumerate(paper_chunks):
                new_chunks.append({
                    "paper_id": pid,
                    "chunk_id": idx,
                    "page": ch["page"],
                    "text": ch["text"]
                })
            metadata[pid] = paper
            added_papers += 1
            time.sleep(2)
        except Exception as err:
            print(f"Skipped {pid}: {err}")

    if not new_chunks:
        print("No valid text chunks extracted from new papers.")
        return

    print(f"\nGenerating embeddings for {len(new_chunks)} new chunks...")
    new_vectors = generate_embeddings([c["text"] for c in new_chunks])

    updated_chunks = all_chunks + new_chunks
    updated_embeddings = new_vectors if all_embeddings.size == 0 else np.vstack([all_embeddings, new_vectors])

    Path("data").mkdir(exist_ok=True)
    chunks_path.write_text(json.dumps(updated_chunks, indent=4, ensure_ascii=False), encoding="utf-8")
    np.save(embeddings_path, updated_embeddings)
    metadata_path.write_text(json.dumps(metadata, indent=4, ensure_ascii=False), encoding="utf-8")

    create_collection()
    store_chunks(new_chunks, new_vectors)
    _cached_chunks = None

    print(f"\nIngested {added_papers} new papers ({len(new_chunks)} chunks).")
    print(f"Knowledge base size: {len({c['paper_id'] for c in updated_chunks})} papers | {len(updated_chunks)} chunks.")


def ingest_uploaded_pdfs(uploaded_files) -> dict:
    """Ingests user-uploaded Streamlit PDF files into data/pdfs, chunks.json, embeddings.npy, and Qdrant."""
    global _cached_chunks

    chunks_path = Path("data/chunks.json")
    embeddings_path = Path("data/embeddings.npy")
    metadata_path = Path("data/papers_metadata.json")
    pdf_folder = Path("data/pdfs")
    pdf_folder.mkdir(parents=True, exist_ok=True)

    all_chunks = json.loads(chunks_path.read_text(encoding="utf-8")) if chunks_path.exists() else []
    all_embeddings = np.load(embeddings_path) if embeddings_path.exists() else np.empty((0, 384), dtype=np.float32)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}

    existing_ids = {c["paper_id"] for c in all_chunks}

    new_chunks = []
    added_papers = []
    skipped_papers = []

    for uploaded_file in uploaded_files:
        raw_stem = Path(uploaded_file.name).stem
        safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_stem).strip("_") or "uploaded_paper"

        if safe_id in existing_ids:
            skipped_papers.append(uploaded_file.name)
            continue

        file_bytes = uploaded_file.getvalue()
        if not file_bytes.startswith(b"%PDF"):
            skipped_papers.append(f"{uploaded_file.name} (invalid PDF)")
            continue

        pdf_path = pdf_folder / f"{safe_id}.pdf"
        pdf_path.write_bytes(file_bytes)

        pages = extract_pdf_text(str(pdf_path))
        save_extracted_text(safe_id, pages)

        txt_path = Path("data/extracted_text") / f"{safe_id}.txt"
        paper_chunks = create_chunks(txt_path.read_text(encoding="utf-8"))

        if not paper_chunks:
            skipped_papers.append(f"{uploaded_file.name} (no extractable text)")
            continue

        for idx, ch in enumerate(paper_chunks):
            new_chunks.append({
                "paper_id": safe_id,
                "chunk_id": idx,
                "page": ch["page"],
                "text": ch["text"]
            })

        metadata[safe_id] = {
            "paper_id": safe_id,
            "title": raw_stem.replace("_", " "),
            "source": "local_upload",
            "filename": uploaded_file.name
        }
        existing_ids.add(safe_id)
        added_papers.append(safe_id)

    if new_chunks:
        new_vectors = generate_embeddings([c["text"] for c in new_chunks])
        updated_chunks = all_chunks + new_chunks
        updated_embeddings = new_vectors if all_embeddings.size == 0 else np.vstack([all_embeddings, new_vectors])

        chunks_path.write_text(json.dumps(updated_chunks, indent=4, ensure_ascii=False), encoding="utf-8")
        np.save(embeddings_path, updated_embeddings)
        metadata_path.write_text(json.dumps(metadata, indent=4, ensure_ascii=False), encoding="utf-8")

        create_collection()
        store_chunks(new_chunks, new_vectors)
        _cached_chunks = None

    return {
        "added": added_papers,
        "skipped": skipped_papers,
        "chunks_added": len(new_chunks)
    }


def generate_answer(question, context):
    if not context:
        return "No relevant research evidence was found."

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from your .env file.")

    client = Groq(api_key=api_key)

    evidence = ""

    for item in context:
        evidence += f"""
Paper ID: {item['paper_id']}
Page: {item['page']}
Relevance Score: {item['score']}
Evidence: {item['text']}
----------------------------
"""

    prompt = f"""
Research Question:
{question}

Retrieved Research Evidence:
{evidence}

Answer the research question using only the supplied evidence.

Rules:
1. Explain the answer clearly.
2. Cite paper IDs and page numbers for factual claims.
3. Do not invent research findings.
4. Mention when the evidence is insufficient.
5. Separate evidence-based findings from suggestions.
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "You are an academic research assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        reasoning_effort="low",
        temperature=0.2,
        max_completion_tokens=2048
    )

    return response.choices[0].message.content


def display_retrieval_evaluation(context, trace=None):
    result = evaluate_retrieval(context)

    print("\n========== RETRIEVAL EVALUATION ==========")
    if trace:
        print("Agentic retrieval rounds:", trace.get("iterations", 1))
        if trace.get("sub_queries"):
            print("Planner follow-up sub-queries:", trace["sub_queries"])
    print("Retrieved chunks:", result["total_chunks"])
    print("Unique papers:", result["unique_papers"])
    print("Average relevance score:", result["average_score"])
    print("Preliminary retrieval quality:", result["retrieval_quality"])


def main():
    from agentic_researcher import iterative_retrieve

    print("=" * 65)
    print("MULTI-AGENT AI RESEARCH ASSISTANT")
    print("=" * 65)

    print("\n1. Ask a Research Question (Agentic Multi-Hop RAG)")
    print("2. Compare Research Papers")
    print("3. Detect Research Gaps")
    print("4. Generate Research Report")
    print("5. Build Knowledge Graph")
    print("6. Search & Ingest New arXiv Papers")

    choice = input("\nSelect an option (1-6): ").strip()

    if choice not in ["1", "2", "3", "4", "5", "6"]:
        print("Invalid option.")
        return

    if choice == "6":
        topic = input("\nEnter arXiv search topic: ").strip()
        if not topic:
            print("Topic cannot be empty.")
            return
        count_raw = input("How many new papers to download? (default 5): ").strip()
        max_papers = int(count_raw) if count_raw.isdigit() and int(count_raw) > 0 else 5
        ingest_arxiv_topic(topic, max_papers=max_papers)
        return

    question = input("\nEnter your research question or topic: ").strip()

    if not question:
        print("Research question cannot be empty.")
        return

    print("\nRunning Agentic Iterative Retrieval (Hybrid Search + Critic + Reranker)...")

    context, trace = iterative_retrieve(question, final_limit=10)

    if not context:
        print("No relevant research evidence was found.")
        return

    display_retrieval_evaluation(context, trace)

    if choice == "1":
        print("\nGenerating research answer...")

        answer = generate_answer(question, context)

        print("\n========== RESEARCH ANSWER ==========")
        print(answer)

        print("\nVerifying citations...")

        verification = verify_answer(answer, context)
        verification = validate_verification(verification, context)

        print("\n========== CITATION EVALUATION ==========")

        for claim in verification.get("claims", []):
            print("\nClaim:", claim.get("claim"))
            print("Verdict:", claim.get("verdict"))
            print("Paper ID:", claim.get("paper_id"))
            print("Page:", claim.get("page"))
            print("Citation Valid:", claim.get("citation_valid"))
            print("Reason:", claim.get("reason"))

        citation_result = evaluate_citations(verification)

        print("\n========== EVALUATION SUMMARY ==========")
        print("Total claims:", citation_result["total_claims"])
        print("Valid citations:", citation_result["valid_citations"])
        print("Citation validity (%):", citation_result["citation_validity"])

    elif choice == "2":
        print("\nComparing research papers...")
        result = compare_research_papers(context)
        print("\n========== PAPER COMPARISON ==========")
        print(result)

    elif choice == "3":
        print("\nDetecting research gaps...")
        result = detect_research_gaps(context)
        print("\n========== RESEARCH GAPS ==========")
        print(result)

    elif choice == "4":
        print("\nGenerating research report...")
        result = generate_research_report(question, context)
        print("\n========== RESEARCH REPORT ==========")
        print(result)

    elif choice == "5":
        print("\nBuilding research knowledge graph...")
        graph = build_knowledge_graph(context)

        print("\n========== KNOWLEDGE GRAPH ==========")
        print("Entities:", len(graph.get("entities", [])))
        print("Relationships:", len(graph.get("relations", [])))

        print("\nSaved to data/knowledge_graph.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\nError:", error)
    finally:
        close_database()