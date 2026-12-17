
import os
from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv
from groq import Groq

load_dotenv(override=True)

MODEL_NAME = "openai/gpt-oss-20b"


def generate_research_report(topic, context):

    if not context:
        return "No research evidence available for report generation."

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
You are an academic research report writer.

Research Topic:
{topic}

Available Research Evidence:
{evidence}

Create a structured academic literature review report.

Use these sections:

1. Title
2. Abstract
3. Introduction
4. Overview of Existing Research
5. Comparison of Research Approaches
6. Key Findings
7. Research Limitations
8. Potential Research Gaps
9. Future Research Directions
10. Conclusion
11. References

Rules:
- Base factual statements only on the supplied evidence.
- Cite paper IDs and page numbers in the report.
- Do not invent authors, publication dates, datasets, or results.
- Clearly identify suggestions as potential future directions.
- Mention when information is unavailable.
- Use formal academic language.
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "You are an academic research report generation assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_completion_tokens=4000
    )

    report = response.choices[0].message.content

    output_folder = Path("data/reports")
    output_folder.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = output_folder / f"research_report_{timestamp}.md"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(report)

    print("\nResearch report saved:", report_path)

    return report
