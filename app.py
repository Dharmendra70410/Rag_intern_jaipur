import logging
import os
import time
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from rag import (
    RAGError,
    create_clients,
    extract_document,
    generate_answer,
    ingest_sections,
    load_settings,
    retrieve_and_rerank,
)


load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

st.set_page_config(
    page_title="Mini RAG | Predusk AI Engineer Assessment",
    page_icon="📚",
    layout="wide",
)
st.title("Mini RAG")
st.caption("Ask questions across your documents and get answers grounded in retrieved passages.")
st.caption("Gemini free-tier prompts may be used to improve Google products; avoid sensitive documents.")
st.caption(
    "This demo has no user isolation; all visitors share one Qdrant collection. "
    "Use public, non-sensitive documents only."
)


def _render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        st.info("No source chunks were found. Add a document in the Knowledge base tab.")
        return

    st.markdown("**Retrieved passages**")
    for index, source in enumerate(sources, start=1):
        page = source.get("page_number")
        location = f"Page {page}" if page else f"Chunk {source['position'] + 1}"
        with st.expander(
            f"[{index}] {source['source_title']} · "
            f"{source.get('section', 'Document')} · {location}"
        ):
            st.write(source["text"])
            st.caption(
                f"Rerank score: {source['rerank_score']:.3f} · "
                f"Chunk ID: {source['chunk_id']}"
            )


def _render_assistant_message(message: dict[str, Any]) -> None:
    if "error" in message:
        st.error(message["error"])
        return

    st.markdown(message["content"])
    metrics = message["metrics"]
    columns = st.columns(3)
    columns[0].metric("Response time", f"{metrics['elapsed']:.2f}s")
    columns[1].metric("Sources used", len(message["sources"]))
    columns[2].metric(
        "Tokens",
        f"{metrics['prompt_tokens'] + metrics['completion_tokens']:,}",
    )
    st.caption(
        f"Prompt {metrics['prompt_tokens']:,} · "
        f"completion {metrics['completion_tokens']:,} · "
        f"query embedding about {metrics['query_embedding_tokens']:,} tokens · "
        f"estimated paid-tier cost ${metrics['estimated_cost']:.6f}"
    )
    _render_sources(message["sources"])


try:
    settings = load_settings()
    gemini_client, qdrant_client, cohere_client = create_clients(settings)
except RAGError as exc:
    st.error(str(exc))
    st.info("Add the missing provider credentials to `.env` and restart the app.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Search settings")
    top_k = st.slider("Vector search Top-K", min_value=3, max_value=20, value=8)
    rerank_top_n = st.slider("Sources after reranking", min_value=1, max_value=8, value=4)
    rerank_top_n = min(rerank_top_n, top_k)
    relevance_threshold = st.slider(
        "Minimum relevance score",
        min_value=0.0,
        max_value=0.5,
        value=0.1,
        step=0.05,
        help="Below this Cohere reranker score the app declines to generate an answer.",
    )
    st.caption(f"Answer model: `{settings.chat_model}`")
    st.caption(f"Reranker: `{settings.rerank_model}`")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

ask_tab, add_tab = st.tabs(["Ask your documents", "Knowledge base"])

with add_tab:
    st.subheader("Build your knowledge base")
    st.caption("Upload a supported file or paste text to make it searchable.")
    uploaded_file = st.file_uploader(
        "Upload a PDF, DOCX, TXT, or Markdown file (optional)",
        type=["pdf", "docx", "txt", "md"],
    )
    with st.form("ingestion_form"):
        document_title = st.text_input("Document or collection name", placeholder="e.g. Product handbook")
        pasted_text = st.text_area(
            "Or paste text",
            height=220,
            placeholder="Paste text to index. You can also upload a document above.",
        )
        ingest_submitted = st.form_submit_button("Index document", type="primary")

    if ingest_submitted:
        try:
            title = document_title.strip()
            if not title:
                title = uploaded_file.name if uploaded_file else ""
            if not title:
                raise ValueError("Enter a document name or upload a file.")
            if uploaded_file is not None:
                sections = extract_document(uploaded_file.name, uploaded_file.getvalue())
            elif pasted_text.strip():
                sections = [{"text": pasted_text, "section": "Pasted text"}]
            else:
                raise ValueError("Upload a supported file or paste text to index.")
            with st.spinner("Chunking, embedding, and storing document..."):
                result = ingest_sections(
                    settings, gemini_client, qdrant_client, title, sections
                )
            st.success(
                f"Indexed {result['chunks']} chunks for **{title}** "
                f"(about {result['embedding_tokens']:,} embedding tokens)."
            )
        except ValueError as exc:
            st.error(str(exc))
        except RAGError as exc:
            st.error(str(exc))

with ask_tab:
    st.subheader("Chat with your documents")
    st.caption("Ask a question in natural language. Each answer includes the passages it used.")
    if not st.session_state.messages:
        st.info("Start by asking about a document in your knowledge base.")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["content"])
            else:
                _render_assistant_message(message)

    question = st.chat_input("Ask a question about your documents...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        started_at = time.perf_counter()
        try:
            with st.chat_message("assistant"):
                with st.spinner("Searching documents, reranking passages, and writing an answer..."):
                    sources, query_embedding_tokens = retrieve_and_rerank(
                        settings,
                        gemini_client,
                        qdrant_client,
                        cohere_client,
                        question,
                        top_k=top_k,
                        rerank_top_n=rerank_top_n,
                    )
                    answer, usage = generate_answer(
                        settings,
                        gemini_client,
                        question,
                        sources,
                        minimum_rerank_score=relevance_threshold,
                    )
                elapsed = time.perf_counter() - started_at
                estimated_cost = (
                    query_embedding_tokens * 0.15
                    + usage["prompt_tokens"] * 0.30
                    + usage["completion_tokens"] * 2.50
                ) / 1_000_000
                assistant_message = {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "metrics": {
                        "elapsed": elapsed,
                        "prompt_tokens": usage["prompt_tokens"],
                        "completion_tokens": usage["completion_tokens"],
                        "query_embedding_tokens": query_embedding_tokens,
                        "estimated_cost": estimated_cost,
                    },
                }
                _render_assistant_message(assistant_message)
            st.session_state.messages.append(assistant_message)
        except RAGError as exc:
            logging.exception("RAG query failed")
            error_message = {"role": "assistant", "error": str(exc)}
            st.session_state.messages.append(error_message)
            with st.chat_message("assistant"):
                _render_assistant_message(error_message)
