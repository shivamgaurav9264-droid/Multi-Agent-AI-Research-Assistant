import json
import os
import time
from collections import defaultdict
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

load_dotenv(override=True)

MODEL_NAME = "openai/gpt-oss-20b"
CHUNKS_PATH = Path("data/chunks.json")
METADATA_PATH = Path("data/papers_metadata.json")
BENCHMARK_PATH = Path("data/benchmark.json")


def group_chunks_by_paper(chunks):
    grouped = defaultdict(list)
    for ch in chunks:
        grouped[ch["paper_id"]].append(ch)
    return grouped


def build_paper_context(paper_id, paper_chunks, metadata):
    meta = metadata.get(paper_id, {})
    title = meta.get("title", "")
    summary = meta.get("summary", "")

    total = len(paper_chunks)
    if total <= 3:
        selected = paper_chunks
    else:
        indices = [0, total // 2, max(1, total - 2)]
        selected = [paper_chunks[i] for i in dict.fromkeys(indices)]

    passages = "\n\n".join(
        f"[Page {c['page']}] {c['text'][:1000]}" for c in selected
    )

    header = f"Paper ID: {paper_id}\n"
    if title:
        header += f"Title: {title}\n"
    if summary:
        header += f"Abstract: {summary}\n"

    return f"{header}\nExcerpts:\n{passages}"


def generate_questions_for_paper(client, context_text):
    prompt = f"""Based ONLY on the research paper below, generate 2 realistic user research questions that this specific paper directly answers:
1. A specific technical or methodological question (about a framework, metric, architecture, or finding in the paper).
2. A broader problem-oriented question (how to solve a challenge addressed by this paper) WITHOUT mentioning the paper's title or authors.

Return valid JSON with this exact schema:
{{
  "questions": [
    "first question?",
    "second question?"
  ]
}}

Research Paper:
{context_text}
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "You output strictly valid JSON containing a 'questions' list of 2 strings."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        response_format={"type": "json_object"},
        reasoning_effort="low",
        temperature=0.3,
        max_completion_tokens=2048
    )

    raw = response.choices[0].message.content.strip()
    data = json.loads(raw)
    questions = data.get("questions", [])
    return [q.strip() for q in questions if isinstance(q, str) and len(q.strip()) > 15]


def main():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not found in .env")

    client = Groq(api_key=api_key)

    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8")) if METADATA_PATH.exists() else {}
    grouped = group_chunks_by_paper(chunks)

    benchmark = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8")) if BENCHMARK_PATH.exists() else []
    seen_questions = {item["question"].strip().lower() for item in benchmark}

    covered_papers = {
        item["relevant_paper_ids"][0]
        for item in benchmark
        if len(item.get("relevant_paper_ids", [])) == 1
    }

    missing_papers = sorted(pid for pid in grouped.keys() if pid not in covered_papers)
    print(f"Existing questions: {len(benchmark)} | Papers still needing questions: {len(missing_papers)}\n")

    for idx, pid in enumerate(missing_papers, start=1):
        context_text = build_paper_context(pid, grouped[pid], metadata)
        try:
            questions = generate_questions_for_paper(client, context_text)
            added = 0
            for q in questions:
                if q.lower() not in seen_questions:
                    seen_questions.add(q.lower())
                    benchmark.append({
                        "question": q,
                        "relevant_paper_ids": [pid]
                    })
                    added += 1
            print(f"[{idx}/{len(missing_papers)}] {pid}: +{added} questions (Total: {len(benchmark)})")
            time.sleep(2.0)
        except Exception as e:
            print(f"[{idx}/{len(missing_papers)}] {pid}: Failed ({e})")
            time.sleep(3)

    BENCHMARK_PATH.write_text(json.dumps(benchmark, indent=4, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== Benchmark Expansion Complete ===")
    print(f"Total benchmark questions saved to {BENCHMARK_PATH}: {len(benchmark)}")


if __name__ == "__main__":
    main()