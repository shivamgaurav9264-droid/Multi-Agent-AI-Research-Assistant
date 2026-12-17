
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv(override=True)

MODEL_NAME = "openai/gpt-oss-20b"


def detect_research_gaps(context):

    if not context:
        return "No research evidence available for gap detection."

    client = Groq(
        api_key=os.getenv("GROQ_API_KEY")
    )

    evidence = ""

    for item in context:
        evidence += f"""
Paper ID: {item['paper_id']}
Page: {item['page']}
Research Content: {item['text']}
--------------------------------
"""

    prompt = f"""
You are an academic research gap detection agent.

Analyze the following research evidence.

RESEARCH EVIDENCE:
{evidence}

Identify the following:

1. Existing Research:
Summarize what the papers have already investigated.

2. Existing Limitations:
Identify limitations explicitly mentioned in the evidence.

3. Unresolved Problems:
Identify problems that the available research does not fully solve.

4. Potential Research Gaps:
Suggest specific areas that deserve further investigation.

5. Future Research Directions:
Suggest practical experiments or research questions.

Rules:
- Use only the supplied evidence for claims about existing studies.
- Do not invent experimental results or paper limitations.
- Clearly label your own suggestions as potential research directions.
- Include paper IDs and page numbers where possible.
- If evidence is insufficient, say so.
- Do not present a potential gap as a proven gap.
- Write in clear academic language.
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "You are an academic research gap detection specialist."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_completion_tokens=2000
    )

    return response.choices[0].message.content
