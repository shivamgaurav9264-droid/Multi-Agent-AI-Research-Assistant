
import os
import json
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

load_dotenv(override=True)

MODEL_NAME = "openai/gpt-oss-20b"


def build_knowledge_graph(context):

    if not context:
        return {"entities": [], "relations": []}

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from .env")

    client = Groq(api_key=api_key)

    evidence = ""

    for item in context:
        evidence += f"""
Paper ID: {item['paper_id']}
Page: {item['page']}
Content: {item['text']}
----------------------------
"""

    prompt = f"""
You are an academic knowledge graph extraction agent.

Extract entities and relationships from the research evidence.

RESEARCH EVIDENCE:
{evidence}

Return ONLY valid JSON in this structure:

{{
    "entities": [
        {{
            "name": "Retrieval Augmented Generation",
            "type": "Technology"
        }}
    ],
    "relations": [
        {{
            "source": "Retrieval Augmented Generation",
            "relation": "reduces",
            "target": "Hallucinations",
            "paper_id": "paper identifier",
            "page": 1
        }}
    ]
}}

Rules:
1. Extract only concepts supported by the evidence.
2. Never invent relationships.
3. Use actual paper IDs and page numbers.
4. Return empty arrays if no valid information is found.
5. Do not include Markdown or explanations.
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "Extract academic entities and relationships. "
                    "Return a JSON object only."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        reasoning_effort="low",
        max_completion_tokens=8192
    )

    choice = response.choices[0]

    result = choice.message.content

    if not result or not result.strip():

        print("\nGroq response diagnostics:")
        print("Finish reason:", choice.finish_reason)
        print("Usage:", response.usage)
        print("Reasoning:", getattr(choice.message, "reasoning", None))

        raise ValueError(
            "Groq returned empty content. Check the diagnostics above."
        )

    result = result.strip()

    if result.startswith("```"):
        result = result.replace("```json", "").replace("```", "").strip()

    try:
        graph = json.loads(result)

    except json.JSONDecodeError:

        start = result.find("{")
        end = result.rfind("}")

        if start == -1 or end == -1:
            raise ValueError(
                "Groq did not return a valid JSON object."
            )

        graph = json.loads(result[start:end + 1])

    if not isinstance(graph, dict):
        raise ValueError("Invalid knowledge graph format.")

    if not isinstance(graph.get("entities"), list):
        raise ValueError("Entities must be a list.")

    if not isinstance(graph.get("relations"), list):
        raise ValueError("Relations must be a list.")

    valid_sources = {
        (str(item["paper_id"]), int(item["page"]))
        for item in context
    }

    for relation in graph["relations"]:

        try:
            source_key = (
                str(relation.get("paper_id", "")),
                int(relation.get("page"))
            )

            relation["evidence_valid"] = (
                source_key in valid_sources
            )

        except (TypeError, ValueError):
            relation["evidence_valid"] = False

    output_folder = Path("data")
    output_folder.mkdir(parents=True, exist_ok=True)

    output_path = output_folder / "knowledge_graph.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            graph,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nKnowledge graph saved:", output_path)

    return graph
