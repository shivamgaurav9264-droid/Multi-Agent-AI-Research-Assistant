
import fitz
from pathlib import Path

def extract_pdf_text(pdf_path):

    document = fitz.open(pdf_path)

    extracted_text = []

    for page_number, page in enumerate(document, start=1):

        text = page.get_text("text")

        extracted_text.append({
            "page": page_number,
            "text": text
        })

    document.close()

    return extracted_text


def save_extracted_text(paper_id, pages):

    folder = Path("data/extracted_text")
    folder.mkdir(parents=True, exist_ok=True)

    file_path = folder / f"{paper_id.replace('/', '_')}.txt"

    with open(file_path, "w", encoding="utf-8") as file:

        for page in pages:
            file.write(f"\n--- PAGE {page['page']} ---\n")
            file.write(page["text"])

    print("Extracted text saved:", file_path)
