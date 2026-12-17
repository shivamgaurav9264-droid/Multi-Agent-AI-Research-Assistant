
def evaluate_retrieval(context):
    if not context:
        return {
            "total_chunks": 0,
            "unique_papers": 0,
            "average_score": 0,
            "retrieval_quality": "NO EVIDENCE"
        }

    scores = [
        float(item.get("score", 0))
        for item in context
    ]

    average_score = sum(scores) / len(scores)
    unique_papers = len({
        item["paper_id"] for item in context
    })

    if average_score >= 0.60:
        quality = "HIGH"
    elif average_score >= 0.45:
        quality = "MODERATE"
    else:
        quality = "LOW"

    return {
        "total_chunks": len(context),
        "unique_papers": unique_papers,
        "average_score": round(average_score, 4),
        "retrieval_quality": quality
    }


def evaluate_citations(verification):
    claims = verification.get("claims", [])

    if not claims:
        return {
            "total_claims": 0,
            "valid_citations": 0,
            "citation_validity": 0
        }

    valid = sum(
        1 for claim in claims
        if claim.get("citation_valid") is True
    )

    return {
        "total_claims": len(claims),
        "valid_citations": valid,
        "citation_validity": round(
            valid / len(claims) * 100, 2
        )
    }
