
import re

def extract_pages(text):

    pattern = r"--- PAGE (\d+) ---"
    sections = re.split(pattern, text)

    pages = []

    for i in range(1, len(sections), 2):

        page_number = int(sections[i])
        page_text = sections[i + 1].strip()

        if page_text:
            pages.append({
                "page": page_number,
                "text": page_text
            })

    return pages


def create_chunks(text, chunk_size=400, overlap=80):

    pages = extract_pages(text)
    chunks = []

    for page in pages:

        words = page["text"].split()

        start = 0

        while start < len(words):

            end = start + chunk_size

            chunk_text = " ".join(words[start:end])

            if chunk_text.strip():
                chunks.append({
                    "page": page["page"],
                    "text": chunk_text
                })

            start += chunk_size - overlap

    return chunks
