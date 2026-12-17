import os
import re
import json
from dotenv import load_dotenv
from groq import Groq

load_dotenv(override=True)

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

MODEL_NAME = "openai/gpt-oss-20b"


def _parse_json_safely(raw_text: str) -> dict:
    if not raw_text:
        return {"claims": []}

    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    try:
        data = json.loads(cleaned)
        if isinstance(data, dict) and isinstance(data.get("claims"), list):
            return data
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                if isinstance(data, dict) and isinstance(data.get("claims"), list):
                    return data
            except json.JSONDecodeError:
                pass

    return {"claims": []}


def verify_answer(answer, context):
    evidence = ""

    for item in context:
        evidence += f"""
Paper ID: {item['paper_id']}
Page: {item['page']}
Passage: {item['text']}
"""

    prompt = f"""
You are an academic citation verification agent.

Generated Answer:
{answer}

Research Evidence:
{evidence}

Verify the key factual claims in the generated answer (up to 8 main claims).

Return a valid JSON object in exactly this structure:

{{
  "claims": [
    {{
      "claim": "A factual claim",
      "verdict": "SUPPORTED",
      "paper_id": "2506.09886v2",
      "page": 3,
      "reason": "Brief explanation based on the evidence"
    }}
  ]
}}

Rules:
- Verdict must be SUPPORTED, PARTIALLY_SUPPORTED, or NOT_SUPPORTED.
- Use only paper IDs and page numbers present in the evidence.
- Keep reasons concise (1-2 sentences).
- Do not invent evidence.
- If no factual claims can be verified, return an empty claims list.
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "You verify academic claims against supplied evidence. Return valid JSON only."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        response_format={"type": "json_object"},
        reasoning_effort="low",
        temperature=0.1,
        max_completion_tokens=4096
    )

    raw_content = response.choices[0].message.content or ""
    return _parse_json_safely(raw_content)