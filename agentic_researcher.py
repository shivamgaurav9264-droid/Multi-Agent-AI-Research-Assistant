import json
import os
import re
from dotenv import load_dotenv
from groq import Groq

from rag_pipeline import retrieve_context, get_reranker, sigmoid

load_dotenv(override=True)

MODEL_NAME = "openai/gpt-oss-20b"


def plan_followup_queries(question: str, initial_context: list) -> dict:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return {"sufficient": True, "missing_aspects": [], "sub_queries": []}

    client = Groq(api_key=api_key)

    snippets = "\n".join(
        f"- [{item['paper_id']} p.{item['page']}] {item['text'][:350]}..."
        for item in initial_context[:6]
    )

    prompt = f"""
You are a Research Retrieval Planner & Evidence Critic Agent.

User Research Question:
{question}

Initial Retrieved Passages:
{snippets}

Assess whether the initial passages provide sufficient, multi-perspective evidence to answer the question thoroughly.
If any key mechanism, comparison, limitation, or multi-hop link is missing, generate 2 targeted search sub-queries to retrieve the missing evidence.

Return strictly valid JSON:
{{
  "sufficient": false,
  "missing_aspects": ["short description of gap 1"],
  "sub_queries": ["targeted query 1", "targeted query 2"]
}}
"""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": "You audit retrieved evidence and output strictly valid JSON."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            response_format={"type": "json_object"},
            reasoning_effort="low",
            temperature=0.2,
            max_completion_tokens=1024
        )
        raw = (response.choices[0].message.content or "").strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw).strip()
        data = json.loads(raw)
        return {
            "sufficient": bool(data.get("sufficient", True)),
            "missing_aspects": data.get("missing_aspects", []),
            "sub_queries": [q for q in data.get("sub_queries", []) if isinstance(q, str)][:2]
        }
    except Exception:
        return {"sufficient": True, "missing_aspects": [], "sub_queries": []}


def iterative_retrieve(question: str, final_limit: int = 10) -> tuple[list, dict]:
    """
    Two-round Agentic RAG retrieval:
    Round 1: Hybrid + Cross-Encoder retrieval on original question.
    Audit: Critic agent checks evidence gaps and proposes sub-queries.
    Round 2: Retrieves for sub-queries, merges, deduplicates, and globally reranks.
    """
    round1_chunks = retrieve_context(question, limit=final_limit, candidate_limit=25)

    audit = plan_followup_queries(question, round1_chunks)
    sub_queries = audit.get("sub_queries", [])

    if audit.get("sufficient") or not sub_queries:
        return round1_chunks, {
            "iterations": 1,
            "sub_queries": [],
            "missing_aspects": []
        }

    # Merge and deduplicate chunks across Round 1 and Round 2
    pool = {}
    for ch in round1_chunks:
        key = (ch["paper_id"], ch["page"], ch["text"][:120])
        pool[key] = ch

    for sq in sub_queries:
        sub_chunks = retrieve_context(sq, limit=6, candidate_limit=15)
        for ch in sub_chunks:
            key = (ch["paper_id"], ch["page"], ch["text"][:120])
            if key not in pool:
                pool[key] = ch

    merged_candidates = list(pool.values())

    # Global Cross-Encoder reranking against the original user question
    reranker = get_reranker()
    pairs = [(question, item["text"]) for item in merged_candidates]
    raw_scores = reranker.predict(pairs)

    for item, raw_score in zip(merged_candidates, raw_scores):
        logit = float(raw_score)
        item["rerank_score"] = round(logit, 4)
        item["score"] = round(sigmoid(logit), 4)

    merged_candidates.sort(key=lambda x: x["rerank_score"], reverse=True)

    trace = {
        "iterations": 2,
        "sub_queries": sub_queries,
        "missing_aspects": audit.get("missing_aspects", [])
    }
    return merged_candidates[:final_limit], trace