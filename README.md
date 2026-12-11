# Predusk AI Engineer Assessment — Mini RAG

A lightweight document question-answering app. It accepts pasted text or PDF, DOCX, TXT, and Markdown files; stores embeddings in Qdrant Cloud; reranks search results with Cohere; and generates context-grounded answers with inline citations using Google Gemini.

## Architecture

```mermaid
flowchart LR
    UI[Streamlit UI] --> INGEST[Text extraction and chunking]
    INGEST --> EMBED[Gemini gemini-embedding-001]
    EMBED --> QDRANT[(Qdrant Cloud)]
    UI --> QUERY[Question]
    QUERY --> EMBED
    QDRANT --> SEARCH[Top-K similarity search]
    SEARCH --> RERANK[Cohere rerank-v3.5]
    RERANK --> LLM[Gemini 3.5 Flash-Lite]
    LLM --> ANSWER[Answer, citations, and source snippets]
```

## Quick start

1. Install Python 3.10 or later.
2. Create and activate a virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

4. Create a local `.env` file beside `app.py` and add the settings below. Do not copy real keys into `.env.example` or commit them.
5. Start the app:

   ```powershell
   streamlit run app.py
   ```

6. In **Knowledge base**, upload a file or paste text and click **Index document**. In **Ask your documents**, ask a question in the chat input. The answer's `[n]` citations correspond to the numbered retrieved passages below it.

The app does not seed fake content. A live query requires at least one indexed document and valid credentials for Gemini, Qdrant, and Cohere.

This demo has no authentication or per-user document isolation: all visitors share the configured Qdrant collection. Only use public, non-sensitive documents in a public deployment. Add authentication and per-user access controls before allowing visitors to upload private documents.

## Environment variables

| Variable | Required | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | Yes | Gemini embeddings and answer generation |
| `GEMINI_CHAT_MODEL` | No | Chat model; defaults to `gemini-3.5-flash-lite` |
| `QDRANT_URL` | Yes | Qdrant Cloud cluster URL |
| `QDRANT_API_KEY` | Yes | Qdrant Cloud API key |
| `QDRANT_COLLECTION` | No | Collection name; defaults to `predusk_mini_rag_gemini` |
| `COHERE_API_KEY` | Yes | Cohere reranker access |
| `COHERE_RERANK_MODEL` | No | Reranker; defaults to `rerank-v3.5` |

Example local configuration (replace placeholders locally; never send keys in chat):

```dotenv
GEMINI_API_KEY=your-gemini-api-key
GEMINI_CHAT_MODEL=gemini-3.5-flash-lite
QDRANT_URL=your-qdrant-cluster-url
QDRANT_API_KEY=your-qdrant-api-key
QDRANT_COLLECTION=predusk_mini_rag_gemini
COHERE_API_KEY=your-cohere-api-key
COHERE_RERANK_MODEL=rerank-v3.5
```

For deployment, configure these values as the hosting platform's secret environment variables; never commit `.env` or put keys in frontend code.

## Retrieval and data details

- **Chunking:** approximately 1,000 tokens per chunk with a 120-token overlap (12%), estimated using `tiktoken`'s `cl100k_base` encoding. PDF pages are kept as sections so citations can include page numbers. DOCX, TXT, Markdown, and pasted text retain document/section and sequential chunk positions.
- **Embedding:** Gemini `gemini-embedding-001` with 768-dimensional, unit-normalized vectors. Document chunks use the `RETRIEVAL_DOCUMENT` task type; questions use `RETRIEVAL_QUERY`.
- **Vector store:** Qdrant Cloud with cosine similarity. Payloads retain document/collection name, source title, section, page number when available, chunk position, chunk ID, and chunk text. A keyword payload index on `document_name` supports filtering during document replacement.
- **Retrieval:** configurable Top-K (3–20) semantic search, followed by Cohere reranking (the UI selects 1–8 final sources). Only reranked sources are passed to the answer model.
- **Answering:** Gemini `gemini-3.5-flash-lite` at temperature 0. Answers are instructed to use only retrieved context; low reranker relevance and empty search results produce an explicit insufficient-context response. Citation labels are numbered from the exact source list displayed under the answer, and invalid citation numbers are removed.
- **Metrics:** elapsed time, API-reported chat prompt/completion tokens, estimated embedding tokens, and an approximate paid-tier Gemini cost estimate. Free-tier calls are uncharged within the account's quota. The estimate excludes Cohere reranking and Qdrant charges; provider pricing may change.

Google AI Studio currently offers free-tier usage for selected Gemini models, subject to quotas and regional/account eligibility. Check the current [pricing](https://ai.google.dev/gemini-api/docs/pricing) and [rate limits](https://ai.google.dev/gemini-api/docs/rate-limits). Free-tier prompts may be used to improve Google products, so do not upload sensitive or confidential documents.

Gemini uses 768-dimensional embeddings here. Vectors from OpenAI or Mistral are not interchangeable with Gemini vectors, even if a collection happens to have the same dimension. Use the new `predusk_mini_rag_gemini` collection; the app detects incompatible dimensions instead of writing mismatched vectors.

## Evaluation

`evaluation/golden_set.json` contains five question/answer pairs based on the provided assessment requirements. To exercise it, index the assessment text (including the chunking, vector DB, reranking, and insufficiency requirements) and submit each question in the app. A retrieval hit is successful when a displayed source contains the fact needed to answer its corresponding question.

The acceptance target is **5/5 retrieval hits** on this small golden set. This is a simple retrieval-success check, not a statistically reliable precision/recall benchmark: it has only five questions and expected facts are not exhaustive. For a meaningful precision/recall evaluation, label relevant chunks for a larger representative query set and report precision@K, recall@K, and answer citation correctness.

## Deployment

Deploy the Streamlit app to Render:

1. Push the project to a GitHub repository. Keep `.env` local; `.gitignore` excludes it. Commit `.env.example`, which contains placeholders only.
2. In Render, choose **New → Blueprint** and connect the repository. Render reads `render.yaml` for the Python version, build/start commands, and non-secret settings.
3. During Blueprint setup, enter `GEMINI_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`, and `COHERE_API_KEY` when prompted. These values are marked `sync: false` and are not stored in `render.yaml`.
4. Deploy, open the Render URL, index a public test document, and verify an answer with citations in the Ask tab.

The public URL cannot be created from this workspace: it needs a GitHub repository and access to a Render account. Never commit `.env` or paste API keys into source files or chat.

The public URL cannot be created from this workspace: it needs provider credentials, a hosted vector database, and access to a deployment account. Do not share API keys in chat or commit them.

## Remarks: limitations and next steps

- The application requires Gemini, Cohere, and Qdrant credentials and sends document text to those providers. Free-tier Gemini data may be used to improve Google products; do not upload sensitive material.
- The default chunker uses token windows, not semantic section boundaries; very short PDF pages may produce small chunks. OCR is not included, so scanned PDFs need preprocessing.
- The score threshold is configurable but is not a calibrated confidence guarantee. Evaluate and tune it for the target document set.
- The displayed cost is an approximate paid-tier Gemini embedding and chat estimate; free-tier requests are not billed within quota. Cohere and Qdrant usage is excluded, and provider pricing can change.
- Production hardening could add authentication, per-user document isolation, deletion controls, background ingestion, rate limiting, structured evaluation, observability, and streaming responses.
