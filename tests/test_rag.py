import unittest
from types import SimpleNamespace
from unittest.mock import patch

from qdrant_client import models

from rag import (
    EMBEDDING_MODEL,
    RAGError,
    Settings,
    _embed_texts,
    _ensure_collection,
    clean_citations,
    chunk_text,
    generate_answer,
    load_settings,
)


class RAGTests(unittest.TestCase):
    def test_chunk_text_uses_overlap(self):
        text = " ".join(f"token{i}" for i in range(2300))

        chunks = chunk_text(text, max_tokens=100, overlap_tokens=12)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunks))
        first_words = chunks[0].split()
        second_words = chunks[1].split()
        overlap = max(
            size
            for size in range(1, min(len(first_words), len(second_words)) + 1)
            if first_words[-size:] == second_words[:size]
        )
        self.assertGreater(overlap, 0)

    def test_chunk_text_rejects_invalid_overlap(self):
        with self.assertRaisesRegex(ValueError, "overlap smaller"):
            chunk_text("some text", max_tokens=10, overlap_tokens=10)

    def test_chunk_text_keeps_moving_past_words_larger_than_chunk_size(self):
        chunks = chunk_text("antidisestablishmentarianism next", max_tokens=1, overlap_tokens=0)

        self.assertEqual(len(chunks), 2)
        self.assertEqual(" ".join(chunks), "antidisestablishmentarianism next")

    def test_clean_citations_removes_out_of_range_labels(self):
        self.assertEqual(
            clean_citations("Supported [1], unsupported [3].", source_count=2),
            "Supported [1], unsupported .",
        )

    def test_embeddings_use_gemini_model_and_report_estimated_tokens(self):
        response = SimpleNamespace(
            embeddings=[SimpleNamespace(values=[1.0] + [0.0] * 767)],
        )
        requests = []
        client = SimpleNamespace(
            models=SimpleNamespace(
                embed_content=lambda **kwargs: requests.append(kwargs) or response
            )
        )

        vectors, tokens = _embed_texts(
            client,
            ["sample text"],
            task_type="RETRIEVAL_DOCUMENT",
        )

        self.assertEqual(len(vectors[0]), 768)
        self.assertEqual(vectors[0][0], 1.0)
        self.assertGreater(tokens, 0)
        self.assertEqual(requests[0]["model"], EMBEDDING_MODEL)
        self.assertEqual(requests[0]["config"].task_type, "RETRIEVAL_DOCUMENT")
        self.assertEqual(requests[0]["config"].output_dimensionality, 768)

    def test_answer_generation_uses_gemini_and_returns_usage(self):
        response = SimpleNamespace(
            text="The policy requires approval [1].",
            usage_metadata=SimpleNamespace(
                prompt_token_count=20,
                candidates_token_count=8,
            ),
        )
        requests = []
        client = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=lambda **kwargs: requests.append(kwargs) or response
            )
        )
        settings = Settings(
            gemini_api_key="test-key",
            qdrant_url="https://example.invalid",
            qdrant_api_key="test-key",
            cohere_api_key="test-key",
            collection_name="test_collection",
            chat_model="gemini-3.5-flash-lite",
            rerank_model="rerank-v3.5",
        )
        sources = [
            {
                "text": "The policy requires approval.",
                "source_title": "Policy",
                "section": "Approvals",
                "page_number": 1,
                "position": 0,
                "chunk_id": "policy-00000",
                "collection_name": "test_collection",
                "rerank_score": 0.9,
            }
        ]

        answer, usage = generate_answer(
            settings,
            client,
            "What does it require?",
            sources,
        )

        self.assertEqual(answer, "The policy requires approval [1].")
        self.assertEqual(usage, {"prompt_tokens": 20, "completion_tokens": 8})
        self.assertEqual(requests[0]["model"], "gemini-3.5-flash-lite")
        self.assertEqual(requests[0]["config"].temperature, 0)

    def test_collection_rejects_old_embedding_dimensions(self):
        client = SimpleNamespace(
            collection_exists=lambda _: True,
            get_collection=lambda _: SimpleNamespace(
                config=SimpleNamespace(
                    params=SimpleNamespace(
                        vectors=models.VectorParams(
                            size=1536,
                            distance=models.Distance.COSINE,
                        )
                    )
                )
            ),
        )

        with self.assertRaisesRegex(RAGError, "new collection name"):
            _ensure_collection(client, "old_collection")

    def test_existing_collection_creates_missing_document_name_index(self):
        created_indexes = []
        client = SimpleNamespace(
            collection_exists=lambda _: True,
            get_collection=lambda _: SimpleNamespace(
                config=SimpleNamespace(
                    params=SimpleNamespace(
                        vectors=models.VectorParams(
                            size=768,
                            distance=models.Distance.COSINE,
                        )
                    )
                ),
                payload_schema={},
            ),
            create_payload_index=lambda **kwargs: created_indexes.append(kwargs),
        )

        _ensure_collection(client, "test_collection")

        self.assertEqual(
            created_indexes,
            [
                {
                    "collection_name": "test_collection",
                    "field_name": "document_name",
                    "field_schema": models.PayloadSchemaType.KEYWORD,
                    "wait": True,
                }
            ],
        )

    def test_new_collection_creates_document_name_index(self):
        created_indexes = []
        client = SimpleNamespace(
            collection_exists=lambda _: False,
            create_collection=lambda **_: None,
            create_payload_index=lambda **kwargs: created_indexes.append(kwargs),
        )

        _ensure_collection(client, "new_collection")

        self.assertEqual(len(created_indexes), 1)
        self.assertEqual(created_indexes[0]["field_name"], "document_name")
        self.assertEqual(
            created_indexes[0]["field_schema"],
            models.PayloadSchemaType.KEYWORD,
        )

    def test_settings_require_gemini_api_key(self):
        with patch.dict(
            "os.environ",
            {
                "GEMINI_API_KEY": "",
                "QDRANT_URL": "https://example.invalid",
                "QDRANT_API_KEY": "test-key",
                "COHERE_API_KEY": "test-key",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(RAGError, "GEMINI_API_KEY"):
                load_settings()

    def test_settings_default_to_verified_gemini_flash_lite_model(self):
        with patch.dict(
            "os.environ",
            {
                "GEMINI_API_KEY": "test-key",
                "QDRANT_URL": "https://example.invalid",
                "QDRANT_API_KEY": "test-key",
                "COHERE_API_KEY": "test-key",
            },
            clear=True,
        ):
            settings = load_settings()

        self.assertEqual(settings.chat_model, "gemini-3.5-flash-lite")


if __name__ == "__main__":
    unittest.main()
