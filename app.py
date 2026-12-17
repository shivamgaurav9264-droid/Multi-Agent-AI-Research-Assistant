import json
import streamlit as st

import vector_store
from rag_pipeline import (
    generate_answer,
    ingest_arxiv_topic,
    ingest_uploaded_pdfs,
    get_chunks
)
from agentic_researcher import iterative_retrieve
from verification_agent import verify_answer
from citation_validator import validate_verification
from analysis_agent import compare_research_papers
from gap_detection_agent import detect_research_gaps
from report_agent import generate_research_report
from knowledge_graph_agent import build_knowledge_graph
from evaluation_agent import evaluate_retrieval, evaluate_citations

st.set_page_config(
    page_title="Multi-Agent AI Research Assistant",
    page_icon="🔬",
    layout="wide"
)


@st.cache_resource
def init_qdrant():
    return vector_store.get_client()


# Keep a single cached Qdrant handle across all Streamlit reruns
vector_store._client = init_qdrant()

st.title("Multi-Agent AI Research Assistant")
st.caption("Agentic Multi-Hop Hybrid RAG • Cross-Encoder Reranking • Automated Citation Verification")

# Sidebar: Knowledge Base Stats, Local PDF Upload & Live arXiv Ingestion
with st.sidebar:
    st.header("Knowledge Base")
    chunks = get_chunks()
    unique_papers = sorted({c["paper_id"] for c in chunks})
    st.metric("Indexed Papers", len(unique_papers))
    st.metric("Total Text Chunks", len(chunks))

    with st.expander("View Indexed Paper IDs"):
        for pid in unique_papers:
            st.code(pid, language=None)

    st.divider()
    st.subheader("Upload Local PDFs")
    uploaded_files = st.file_uploader(
        "Select research PDFs",
        type=["pdf"],
        accept_multiple_files=True
    )
    if st.button("Ingest Uploaded PDFs", use_container_width=True):
        if not uploaded_files:
            st.warning("Upload at least one PDF file first.")
        else:
            with st.spinner(f"Extracting, chunking & indexing {len(uploaded_files)} PDF(s)..."):
                summary = ingest_uploaded_pdfs(uploaded_files)
            if summary["added"]:
                st.success(f"Added {len(summary['added'])} paper(s) ({summary['chunks_added']} chunks)!")
            if summary["skipped"]:
                st.info(f"Skipped: {', '.join(summary['skipped'])}")
            if summary["added"]:
                st.rerun()

    st.divider()
    st.subheader("Ingest New arXiv Papers")
    new_topic = st.text_input("arXiv Search Topic", placeholder="e.g., graph neural networks RAG")
    num_papers = st.slider("Papers to Collect", min_value=1, max_value=10, value=3)
    if st.button("Search & Ingest Papers", use_container_width=True):
        if not new_topic.strip():
            st.warning("Enter an arXiv search topic first.")
        else:
            with st.spinner(f"Searching and ingesting up to {num_papers} papers..."):
                ingest_arxiv_topic(new_topic.strip(), max_papers=num_papers)
            st.success("Knowledge base updated!")
            st.rerun()

# Main Query Input
question = st.text_input(
    "Research Question or Topic",
    placeholder="e.g., Compare how Ragas, FAIR-RAG, and conformal claim filtering enforce faithfulness in RAG systems."
)

col_k, _ = st.columns([1, 3])
with col_k:
    top_k = st.selectbox("Evidence Chunks", options=[6, 8, 10, 12], index=2)

tabs = st.tabs([
    "1. Agentic Q&A + Citations",
    "2. Paper Comparison",
    "3. Research Gap Detection",
    "4. Literature Review Report",
    "5. Knowledge Graph"
])


def run_retrieval(query: str, limit: int):
    with st.spinner("Running 2-Round Agentic Retrieval (Hybrid Search + Critic + Cross-Encoder)..."):
        context, trace = iterative_retrieve(query, final_limit=limit)
    return context, trace


def render_retrieval_metrics(context: list, trace: dict):
    metrics = evaluate_retrieval(context)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Retrieval Rounds", trace.get("iterations", 1))
    c2.metric("Retrieved Chunks", metrics["total_chunks"])
    c3.metric("Unique Papers", metrics["unique_papers"])
    c4.metric("Avg Relevance", f"{metrics['average_score']} ({metrics['retrieval_quality']})")

    if trace.get("sub_queries"):
        st.info(f"**Planner Follow-Up Queries:** {' | '.join(trace['sub_queries'])}")

    with st.expander("Inspect Retrieved Evidence Passages"):
        for idx, item in enumerate(context, start=1):
            st.markdown(f"**#{idx} — Paper `{item['paper_id']}` (Page {item['page']}) | Relevance: `{item['score']}`**")
            st.write(item["text"])
            st.divider()


def build_dot_graph(graph: dict) -> str:
    lines = [
        'digraph KnowledgeGraph {',
        '  rankdir=LR;',
        '  bgcolor="transparent";',
        '  node [shape=box, style="rounded,filled", fillcolor="#1e293b", fontcolor="#f8fafc", color="#38bdf8", fontname="Helvetica", fontsize=11];',
        '  edge [color="#94a3b8", fontcolor="#cbd5e1", fontname="Helvetica", fontsize=9];'
    ]
    for rel in graph.get("relations", []):
        src = str(rel.get("source", "")).replace('"', '\\"')
        tgt = str(rel.get("target", "")).replace('"', '\\"')
        lbl = str(rel.get("relation", "")).replace('"', '\\"')
        pid = str(rel.get("paper_id", "")).replace('"', '\\"')
        if src and tgt:
            lines.append(f'  "{src}" -> "{tgt}" [label="{lbl}\\n({pid})"];')
    lines.append("}")
    return "\n".join(lines)


# Tab 1: Agentic Q&A + Citation Verification
with tabs[0]:
    if st.button("Run Agentic Q&A & Verify Citations", type="primary"):
        if not question.strip():
            st.warning("Please enter a research question above.")
        else:
            context, trace = run_retrieval(question.strip(), top_k)
            if not context:
                st.error("No relevant research evidence found.")
            else:
                render_retrieval_metrics(context, trace)

                with st.spinner("Synthesizing evidence-grounded answer..."):
                    answer = generate_answer(question.strip(), context)

                st.subheader("Synthesized Research Answer")
                st.markdown(answer)

                with st.spinner("Running Citation Verification & Validation Agents..."):
                    verification = verify_answer(answer, context)
                    verification = validate_verification(verification, context)
                    cit_summary = evaluate_citations(verification)

                st.subheader("Citation Verification Audit")
                m1, m2, m3 = st.columns(3)
                m1.metric("Extracted Claims", cit_summary["total_claims"])
                m2.metric("Verified Citations", cit_summary["valid_citations"])
                m3.metric("Citation Validity", f"{cit_summary['citation_validity']}%")

                for claim in verification.get("claims", []):
                    is_valid = claim.get("citation_valid", False)
                    verdict = claim.get("verdict", "UNKNOWN")
                    badge = "✅" if is_valid and verdict == "SUPPORTED" else "⚠️"
                    with st.expander(f"{badge} [{verdict}] {claim.get('claim', '')}"):
                        st.write(f"**Cited Source:** `{claim.get('paper_id')}` (Page {claim.get('page')})")
                        st.write(f"**Source Exists in Context:** `{is_valid}`")
                        st.write(f"**Audit Note:** {claim.get('reason')}")

# Tab 2: Paper Comparison
with tabs[1]:
    if st.button("Compare Retrieved Research Papers", type="primary"):
        if not question.strip():
            st.warning("Please enter a research topic or question above.")
        else:
            context, trace = run_retrieval(question.strip(), top_k)
            if context:
                render_retrieval_metrics(context, trace)
                with st.spinner("Running Analysis Agent..."):
                    comparison = compare_research_papers(context)
                st.markdown(comparison)

# Tab 3: Gap Detection
with tabs[2]:
    if st.button("Detect Research Gaps", type="primary"):
        if not question.strip():
            st.warning("Please enter a research topic or question above.")
        else:
            context, trace = run_retrieval(question.strip(), top_k)
            if context:
                render_retrieval_metrics(context, trace)
                with st.spinner("Running Gap Detection Agent..."):
                    gaps = detect_research_gaps(context)
                st.markdown(gaps)

# Tab 4: Literature Review Report
with tabs[3]:
    if st.button("Generate Full Literature Review Report", type="primary"):
        if not question.strip():
            st.warning("Please enter a research topic or question above.")
        else:
            context, trace = run_retrieval(question.strip(), top_k)
            if context:
                render_retrieval_metrics(context, trace)
                with st.spinner("Running Report Generation Agent..."):
                    report = generate_research_report(question.strip(), context)
                st.markdown(report)
                st.download_button(
                    label="Download Report (.md)",
                    data=report,
                    file_name="literature_review_report.md",
                    mime="text/markdown"
                )

# Tab 5: Knowledge Graph
with tabs[4]:
    if st.button("Extract Knowledge Graph", type="primary"):
        if not question.strip():
            st.warning("Please enter a research topic or question above.")
        else:
            context, trace = run_retrieval(question.strip(), top_k)
            if context:
                render_retrieval_metrics(context, trace)
                with st.spinner("Running Knowledge Graph Extraction Agent..."):
                    graph = build_knowledge_graph(context)

                g1, g2 = st.columns(2)
                g1.metric("Extracted Entities", len(graph.get("entities", [])))
                g2.metric("Verified Relations", len(graph.get("relations", [])))

                if graph.get("relations"):
                    st.subheader("Concept Relationship Graph")
                    st.graphviz_chart(build_dot_graph(graph), use_container_width=True)

                st.subheader("Entities")
                st.dataframe(graph.get("entities", []), use_container_width=True)

                st.subheader("Relationships")
                st.dataframe(graph.get("relations", []), use_container_width=True)

                st.download_button(
                    label="Download Knowledge Graph (.json)",
                    data=json.dumps(graph, indent=4, ensure_ascii=False),
                    file_name="knowledge_graph.json",
                    mime="application/json"
                )