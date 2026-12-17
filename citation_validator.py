
def validate_verification(verification, context):

    valid_sources = set()

    for item in context:
        valid_sources.add(
            (str(item["paper_id"]), int(item["page"]))
        )

    validated_claims = []

    for claim in verification.get("claims", []):

        paper_id = str(claim.get("paper_id", "")).strip()

        try:
            page = int(claim.get("page"))
        except (TypeError, ValueError):
            page = None

        citation_exists = (
            paper_id,
            page
        ) in valid_sources

        updated_claim = claim.copy()
        updated_claim["citation_valid"] = citation_exists

        if not citation_exists:
            updated_claim["verdict"] = "NOT_SUPPORTED"
            updated_claim["reason"] = (
                "The cited paper ID or page number "
                "was not found in the retrieved evidence."
            )

        validated_claims.append(updated_claim)

    return {"claims": validated_claims}
