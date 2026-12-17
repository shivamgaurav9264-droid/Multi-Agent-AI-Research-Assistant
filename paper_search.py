
import requests
import xml.etree.ElementTree as ET

def search_papers(topic, max_results=10):

    url = "https://export.arxiv.org/api/query"

    params = {
        "search_query": f"all:{topic}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance"
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    root = ET.fromstring(response.text)

    namespace = {
        "atom": "http://www.w3.org/2005/Atom"
    }

    papers = []

    for entry in root.findall("atom:entry", namespace):

        title = entry.findtext("atom:title", default="", namespaces=namespace)
        summary = entry.findtext("atom:summary", default="", namespaces=namespace)
        published = entry.findtext("atom:published", default="", namespaces=namespace)
        paper_url = entry.findtext("atom:id", default="", namespaces=namespace)

        authors = [
            author.findtext("atom:name", default="", namespaces=namespace)
            for author in entry.findall("atom:author", namespace)
        ]

        papers.append({
            "title": " ".join(title.split()),
            "summary": " ".join(summary.split()),
            "published": published,
            "authors": authors,
            "url": paper_url
        })

    return papers
