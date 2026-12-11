import hashlib
import logging
import math
import os
import re
import uuid
from dataclasses import dataclass
from io import BytesIO
from typing import Any

import cohere
import tiktoken
from docx import Document
from google import genai
from google.genai import types
from pypdf import PdfReader
from qdrant_client import QdrantClient, models


logger = logging.getLogger(__name__)
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768
CHUNK_TOKENS = 1000
CHUNK_OVERLAP = 120


class RAGError(RuntimeError):
    """A user-actionable configuration or provider error."""


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    qdrant_url: str
    qdrant_api_key: str
    cohere_api_key: str
    collection_name: str
    chat_model: str
    rerank_model: str


def load_settings() -> Settings:
    required = {
        "GEMINI_API_KEY": os.getenv("GEMINI_API_KEY"),
        "QDRANT_URL": os.getenv("QDRANT_URL"),
        "QDRANT_API_KEY": os.getenv("QDRANT_API_KEY"),
        "COHERE_API_KEY": os.getenv("COHERE_API_KEY"),
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise RAGError(
            "Configure the following environment variables before using the app: "
            + ", ".join(missing)
        )
    return Settings(
        gemini_api_key=required["GEMINI_API_KEY"] or "",
        qdrant_url=required["QDRANT_URL"] or "",
        qdrant_api_key=required["QDRANT_API_KEY"] or "",
        cohere_api_key=required["COHERE_API_KEY"] or "",
        collection_name=os.getenv("QDRANT_COLLECTION", "predusk_mini_rag_gemini"),
        chat_model=os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite"),
        rerank_model=os.getenv("COHERE_RERANK_MODEL", "rerank-v3.5"),
    )


def create_clients(
    settings: Settings,
) -> tuple[genai.Client, QdrantClient, cohere.ClientV2]:
    try:
        return (
            genai.Client(api_key=settings.gemini_api_key),
            QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key),
            cohere.ClientV2(api_key=settings.cohere_api_key),
        )
    except Exception as exc:
        logger.exception("Could not initialize RAG provider clients")
        raise RAGError(f"Could not initialize provider clients: {exc}") from exc


def _encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


def chunk_text(
    text: str,
    max_tokens: int = CHUNK_TOKENS,
    overlap_tokens: int = CHUNK_OVERLAP,
) -> list[str]:
    if max_tokens <= 0 or overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError("Chunk size must be positive and overlap smaller than chunk size.")
    parts = re.findall(r"\S+(?:\s+|$)", text.strip())
    if not parts:
        return []

    encoding = _encoding()
    part_token_counts = [len(encoding.encode(part)) for part in parts]
    chunks: list[str] = []
    start = 0
    while start < len(parts):
        end = start
        token_count = 0
        while end < len(parts) and (
            token_count + part_token_counts[end] <= max_tokens or end == start
        ):
            token_count += part_token_counts[end]
            end += 1
        chunk = "".join(parts[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end == len(parts):
            break

        next_start = end
        overlap_count = 0
        while next_start > start and overlap_count < overlap_tokens:
            next_start -= 1
            overlap_count += part_token_counts[next_start]
        if next_start <= start:
            next_start = end
        start = next_start
    return chunks


def extract_document(filename: str, content: bytes) -> list[dict[str, Any]]:
    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if extension == "pdf":
        pages = PdfReader(BytesIO(content)).pages
        sections = [
            {"text": page.extract_text() or "", "section": f"Page {index}", "page_number": index}
            for index, page in enumerate(pages, start=1)
        ]
    elif extension == "docx":
        document = Document(BytesIO(content))
        sections = [{"text": "\n".join(p.text for p in document.paragraphs), "section": "Document"}]
    elif extension in {"txt", "md"}:
        sections = [{"text": content.decode("utf-8-sig"), "section": "Document"}]
    else:
        raise ValueError("Unsupported file type. Upload a PDF, DOCX, TXT, or Markdown file.")

    if not any(section["text"].strip() for section in sections):
        raise ValueError("No readable text was found in the document.")
    return sections


def _ensure_collection(client: QdrantClient, collection_name: str) -> None:
    try:
        needs_document_name_index = True
        if client.collection_exists(collection_name):
            collection = client.get_collection(collection_name)
            vector_config = collection.config.params.vectors
            if not isinstance(vector_config, models.VectorParams):
                raise RAGError(
                    f"Collection '{collection_name}' does not use a single unnamed vector. "
                    "Choose a new QDRANT_COLLECTION for this app."
                )
            if vector_config.size != EMBEDDING_DIMENSIONS:
                raise RAGError(
                    f"Collection '{collection_name}' uses {vector_config.size}-dimension "
                    f"vectors, but {EMBEDDING_MODEL} uses {EMBEDDING_DIMENSIONS}. "
                    "Set QDRANT_COLLECTION to a new collection name."
                )
            needs_document_name_index = (
                "document_name" not in (collection.payload_schema or {})
            )
        else:
            client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=EMBEDDING_DIMENSIONS,
                    distance=models.Distance.COSINE,
                ),
            )
        if needs_document_name_index:
            client.create_payload_index(
                collection_name=collection_name,
                field_name="document_name",
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=True,
            )
    except RAGError:
        raise
    except Exception as exc:
        logger.exception("Could not prepare Qdrant collection %s", collection_name)
        raise RAGError(f"Could not prepare Qdrant collection '{collection_name}': {exc}") from exc


def _embed_texts(
    client: genai.Client,
    texts: list[str],
    task_type: str,
) -> tuple[list[list[float]], int]:
    vectors: list[list[float]] = []
    token_count = 0
    try:
        for offset in range(0, len(texts), 64):
            batch = texts[offset : offset + 64]
            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=EMBEDDING_DIMENSIONS,
                ),
            )
            embeddings = response.embeddings or []
            if len(embeddings) != len(batch):
                raise RAGError("Gemini returned an unexpected number of embeddings.")
            for embedding in embeddings:
                values = list(embedding.values or [])
                if len(values) != EMBEDDING_DIMENSIONS:
                    raise RAGError(
                        f"Gemini returned a {len(values)}-dimension embedding; "
                        f"expected {EMBEDDING_DIMENSIONS}."
                    )
                magnitude = math.sqrt(sum(value * value for value in values))
                if magnitude == 0:
                    raise RAGError("Gemini returned an empty embedding vector.")
                vectors.append([value / magnitude for value in values])
            token_count += sum(len(_encoding().encode(text)) for text in batch)
    except RAGError:
        raise
    except Exception as exc:
        logger.exception("Gemini embedding request failed")
        raise RAGError(f"Gemini embedding request failed: {exc}") from exc
    return vectors, token_count


def _all_document_points(client: QdrantClient, collection_name: str, document_name: str):
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_name",
                        match=models.MatchValue(value=document_name),
                    )
                ]
            ),
            limit=256,
            with_payload=["doc_id"],
            with_vectors=False,
            offset=offset,
        )
        yield from points
        if offset is None:
            break


def ingest_sections(
    settings: Settings,
    gemini_client: genai.Client,
    qdrant_client: QdrantClient,
    document_name: str,
    sections: list[dict[str, Any]],
) -> dict[str, int]:
    prepared: list[dict[str, Any]] = []
    doc_id = hashlib.sha256(
        (document_name + "\0" + "\n".join(s["text"] for s in sections)).encode("utf-8")
    ).hexdigest()[:32]
    for section in sections:
        for chunk in chunk_text(section["text"]):
            prepared.append(
                {
                    "text": chunk,
                    "section": section.get("section", "Document"),
                    "page_number": section.get("page_number"),
                    "position": len(prepared),
                    "chunk_id": f"{doc_id}-{len(prepared):05d}",
                }
            )
    if not prepared:
        raise ValueError("The document contains no text to index.")

    _ensure_collection(qdrant_client, settings.collection_name)
    vectors, embedding_tokens = _embed_texts(
        gemini_client,
        [chunk["text"] for chunk in prepared],
        task_type="RETRIEVAL_DOCUMENT",
    )
    points = [
        models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk["chunk_id"])),
            vector=vector,
            payload={
                **chunk,
                "document_name": document_name,
                "collection_name": settings.collection_name,
                "source_title": document_name,
                "doc_id": doc_id,
            },
        )
        for chunk, vector in zip(prepared, vectors)
    ]

    try:
        qdrant_client.upsert(
            collection_name=settings.collection_name,
            points=points,
            wait=True,
        )
        stale_ids = [
            point.id
            for point in _all_document_points(
                qdrant_client, settings.collection_name, document_name
            )
            if point.payload.get("doc_id") != doc_id
        ]
        if stale_ids:
            qdrant_client.delete(
                collection_name=settings.collection_name,
                points_selector=models.PointIdsList(points=stale_ids),
                wait=True,
            )
    except Exception as exc:
        logger.exception("Could not save document chunks in Qdrant")
        raise RAGError(f"Could not save document chunks in Qdrant: {exc}") from exc

    logger.info(
        "Indexed %s chunks for %s in collection %s",
        len(points),
        document_name,
        settings.collection_name,
    )
    return {"chunks": len(points), "embedding_tokens": embedding_tokens}


def retrieve_and_rerank(
    settings: Settings,
    gemini_client: genai.Client,
    qdrant_client: QdrantClient,
    cohere_client: cohere.ClientV2,
    query: str,
    top_k: int = 8,
    rerank_top_n: int = 4,
) -> tuple[list[dict[str, Any]], int]:
    if not query.strip():
        raise ValueError("Enter a question before searching.")
    if top_k < 1 or rerank_top_n < 1 or rerank_top_n > top_k:
        raise ValueError("Reranked result count must be between 1 and Top-K.")
    _ensure_collection(qdrant_client, settings.collection_name)
    query_vectors, embedding_tokens = _embed_texts(
        gemini_client,
        [query],
        task_type="RETRIEVAL_QUERY",
    )
    try:
        result = qdrant_client.query_points(
            collection_name=settings.collection_name,
            query=query_vectors[0],
            limit=top_k,
            with_payload=True,
        )
        candidates = [
            {**point.payload, "vector_score": point.score}
            for point in result.points
            if point.payload
        ]
    except Exception as exc:
        logger.exception("Qdrant similarity search failed")
        raise RAGError(f"Qdrant similarity search failed: {exc}") from exc
    if not candidates:
        return [], embedding_tokens

    try:
        reranked = cohere_client.rerank(
            model=settings.rerank_model,
            query=query,
            documents=[candidate["text"] for candidate in candidates],
            top_n=min(rerank_top_n, len(candidates)),
        )
    except Exception as exc:
        logger.exception("Cohere reranking failed")
        raise RAGError(f"Cohere reranking failed: {exc}") from exc
    results = []
    for item in reranked.results:
        results.append(
            {
                **candidates[item.index],
                "rerank_score": float(item.relevance_score),
            }
        )
    return results, embedding_tokens


def clean_citations(answer: str, source_count: int) -> str:
    def replace_invalid(match: re.Match[str]) -> str:
        number = int(match.group(1))
        return match.group(0) if 1 <= number <= source_count else ""

    return re.sub(r"\[(\d+)\]", replace_invalid, answer).strip()


def generate_answer(
    settings: Settings,
    gemini_client: genai.Client,
    query: str,
    sources: list[dict[str, Any]],
    minimum_rerank_score: float = 0.1,
) -> tuple[str, dict[str, int]]:
    if not sources:
        return "I couldn't find relevant information in the indexed documents.", {
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }
    if max(source["rerank_score"] for source in sources) < minimum_rerank_score:
        return "I couldn't find sufficiently relevant information to answer that confidently.", {
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }

    context = "\n\n".join(
        f"[{index}] Source: {source['source_title']} | "
        f"Section: {source.get('section', 'Document')} | "
        f"Page: {source.get('page_number') or 'N/A'}\n{source['text']}"
        for index, source in enumerate(sources, start=1)
    )
    prompt = (
        "Answer the question using only the supplied source excerpts. "
        "Cite factual claims with the exact source labels, such as [1] or [2]. "
        "Do not invent citations or facts. If the excerpts do not contain the answer, "
        "say that you do not have enough information.\n\n"
        f"Source excerpts:\n{context}\n\nQuestion: {query}"
    )
    try:
        response = gemini_client.models.generate_content(
            model=settings.chat_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction="You are a careful document question-answering assistant.",
                temperature=0,
            ),
        )
    except Exception as exc:
        logger.exception("Gemini answer generation failed")
        raise RAGError(f"Gemini answer generation failed: {exc}") from exc

    answer = response.text or ""
    usage = response.usage_metadata
    return clean_citations(answer, len(sources)), {
        "prompt_tokens": usage.prompt_token_count if usage else 0,
        "completion_tokens": usage.candidates_token_count if usage else 0,
    }
