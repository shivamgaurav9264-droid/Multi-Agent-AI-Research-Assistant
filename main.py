
import json
from pathlib import Path

from paper_search import search_papers
from pdf_downloader import download_pdf
from pdf_extractor import extract_pdf_text, save_extracted_text


def main():

    print("=" * 55)
    print("MULTI-AGENT AI RESEARCH ASSISTANT")
    print("=" * 55)

    topic = input("\nEnter your research topic: ")

    print("\nSearching academic papers...")

    papers = search_papers(topic, max_results=3)

    if not papers:
        print("No papers found.")
        return

    Path("data").mkdir(exist_ok=True)

    for i, paper in enumerate(papers, start=1):

        print(f"\nPaper {i}: {paper['title']}")

        paper_id = paper["url"].split("/")[-1]

        try:
            pdf_path = download_pdf(paper_id)

            pages = extract_pdf_text(pdf_path)

            save_extracted_text(paper_id, pages)

            print("Total pages extracted:", len(pages))

        except Exception as error:
            print("Paper processing failed:", error)

    with open("data/papers.json", "w", encoding="utf-8") as file:
        json.dump(papers, file, indent=4, ensure_ascii=False)

    print("\nResearch paper processing completed!")


if __name__ == "__main__":
    main()
