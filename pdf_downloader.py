
import requests
from pathlib import Path

def download_pdf(paper_id):

    url = f"https://arxiv.org/pdf/{paper_id}.pdf"

    folder = Path("data/pdfs")
    folder.mkdir(parents=True, exist_ok=True)

    file_path = folder / f"{paper_id.replace('/', '_')}.pdf"

    response = requests.get(url, timeout=60)
    response.raise_for_status()

    if not response.content.startswith(b"%PDF"):
        raise ValueError("The downloaded file is not a valid PDF.")

    file_path.write_bytes(response.content)

    print("PDF downloaded:", file_path)

    return str(file_path)
