
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv(override=True)

MODEL_NAME = "openai/gpt-oss-20b"


def compare_research_papers(context):

    if not context:
        return "No research evidence available for comparison."

    client = Groq(
        api_key=os.getenv("GROQ_API_KEY")
    )

    evidence = ""

    for item in context:
        evidence += f"""
Paper ID: {item['paper_id']}
Page: {item['page']}
Content: {item['text']}
-----------------------------
"""

    prompt = f"""
You are an expert academic research analyst.

Analyze and compare the following research paper evidence.

RESEARCH EVIDENCE:
{evidence}

Prepare a structured comparison with these sections:

1. Research Objectives
2. Methodologies
3. Datasets Used
4. Key Findings
5. Limitations
6. Similarities Between Papers
7. Differences Between Papers
8. Potential Research Gaps

Important rules:
- Use only the supplied evidence.
- Do not invent datasets, results, or methodologies.
- Mention paper IDs and page numbers when possible.
- Clearly state when information is unavailable.
- Distinguish evidence from your interpretation.
- Write in clear academic language.
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "You are an academic research paper analysis agent."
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
