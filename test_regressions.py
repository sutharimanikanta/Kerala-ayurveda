import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from rank_bm25 import BM25Okapi

os.environ.setdefault("GROQ_API_KEY", "test-key")

import config
from agents import FinalizationAgent
from orchestrator import MainOrchestrator
from pdf_processor import PDFProcessor
from rag_pipeline import RAGPipeline


class PDFProcessingRegressionTests(unittest.TestCase):
    def test_pages_and_ocr_metadata_are_preserved(self):
        processor = PDFProcessor(ocr_enabled=False)
        processor._ocr_page_numbers = {1}
        pages = [
            (1, ("OCR page sentence with enough words. " * 12)),
            (2, ("Second page sentence with enough words. " * 12)),
        ]

        chunks = processor.create_chunks(
            pages, "sample", chunk_size=20, chunk_overlap=5, min_chunk_length=20
        )

        self.assertTrue(chunks)
        self.assertTrue(all(chunk["page"] == 1 for chunk in chunks if "OCR page" in chunk["text"]))
        self.assertTrue(all(chunk["page"] == 2 for chunk in chunks if "Second page" in chunk["text"]))
        self.assertTrue(any(chunk["metadata"]["ocr_applied"] for chunk in chunks))

    def test_language_and_normalization(self):
        processor = PDFProcessor(ocr_enabled=False)
        normalized = processor.normalize_text("Header\n12\n\nBody   text")

        self.assertEqual(normalized, "Header Body text")
        self.assertEqual(processor.detect_language("औषध संस्कृत"), "sanskrit")
        self.assertEqual(processor.detect_language("കായികരോഗം"), "malayalam")
        self.assertEqual(processor.detect_language("English औषध"), "mixed")


class IngestionRegressionTests(unittest.TestCase):
    def _pipeline(self, metadata=None):
        pipeline = object.__new__(RAGPipeline)
        pipeline.corpus_metadata = metadata or {
            "processed_files": {},
            "product_knowledge_version": "1.0",
            "last_updated": None,
        }
        pipeline.collection = Mock()
        pipeline.embedding_model = Mock()
        pipeline.embedding_model.encode.return_value = np.array([1.0, 0.0])
        pipeline.chunks = []
        pipeline.pdf_processor = Mock()
        pipeline.pdf_processor.extract_pages.return_value = [(1, "A complete page of text")]
        pipeline.pdf_processor.create_chunks.side_effect = lambda pages, doc_id, **kwargs: [
            {
                "chunk_id": f"{doc_id}_p1_c0",
                "doc_id": doc_id,
                "page": 1,
                "text": "A complete page of text",
                "metadata": {},
            }
        ]
        pipeline._infer_doc_type = Mock(return_value="traditional")
        pipeline._save_corpus_metadata = Mock()
        return pipeline

    def test_duplicate_hash_is_skipped_before_extraction(self):
        pipeline = self._pipeline()
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "reference.pdf"
            pdf_path.write_bytes(b"same-pdf-content")
            pipeline._process_pdfs([str(pdf_path)])
            pipeline.pdf_processor.extract_pages.reset_mock()

            renamed_path = Path(temp_dir) / "renamed.pdf"
            renamed_path.write_bytes(b"same-pdf-content")
            pipeline._process_pdfs([str(renamed_path)])

        pipeline.pdf_processor.extract_pages.assert_not_called()
        self.assertEqual(len(pipeline.corpus_metadata["processed_files"]), 1)

    def test_changed_file_deletes_previous_chunks_after_new_chunks_are_stored(self):
        pipeline = self._pipeline()
        pipeline.collection.get.return_value = {"ids": ["old_chunk"]}

        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "reference.pdf"
            pdf_path.write_bytes(b"first")
            pipeline._process_pdfs([str(pdf_path)])
            pipeline.corpus_metadata["processed_files"]["reference"]["chunk_ids"] = ["old_chunk"]
            pipeline.collection.delete.reset_mock()

            pdf_path.write_bytes(b"second")
            pipeline._process_pdfs([str(pdf_path)])

        pipeline.collection.delete.assert_called_once_with(ids=["old_chunk"])
        metadata = pipeline.corpus_metadata["processed_files"]["reference"]
        self.assertEqual(len(metadata["hash"]), 64)
        self.assertNotEqual(metadata["chunk_ids"], ["old_chunk"])

    def test_constructor_processes_supplied_pdfs_even_when_corpus_exists(self):
        fake_client = Mock()
        fake_client.get_collection.return_value = Mock()
        fake_groq = Mock()

        with patch("compliance_rag.config.validate_config"), patch(
            "rag_pipeline.chromadb.PersistentClient", return_value=fake_client
        ), patch(
            "rag_pipeline.SentenceTransformer"
        ), patch("rag_pipeline.PDFProcessor"), patch(
            "rag_pipeline.Groq", return_value=fake_groq
        ), patch.object(
            RAGPipeline, "_load_corpus_metadata", return_value={
                "processed_files": {},
                "product_knowledge_version": None,
                "last_updated": None,
            }
        ), patch.object(
            RAGPipeline, "_is_corpus_ready", return_value=True
        ), patch.object(
            RAGPipeline, "_load_existing_corpus"
        ), patch.object(
            RAGPipeline, "_add_product_knowledge"
        ), patch.object(
            RAGPipeline, "_process_pdfs"
        ) as process_pdfs, patch.object(
            RAGPipeline, "_save_corpus_metadata"
        ), patch.object(
            RAGPipeline, "_build_bm25_index"
        ), patch.object(
            RAGPipeline, "_log_corpus_stats"
        ):
            RAGPipeline(pdf_paths=["additional.pdf"])

        process_pdfs.assert_called_once_with(["additional.pdf"])


class RetrievalRegressionTests(unittest.TestCase):
    def test_hybrid_score_is_exposed_and_controls_ranking(self):
        pipeline = object.__new__(RAGPipeline)
        pipeline.embedding_model = SimpleNamespace(encode=lambda query: np.array([1.0, 0.0]))
        pipeline.chunks = [
            {
                "chunk_id": "lexical",
                "doc_id": "nalpamaradi_product_info",
                "page": 1,
                "text": "rare ayurvedic keyword",
                "embedding": np.array([0.0, 1.0]),
                "corpus_type": "product",
                "metadata": {},
            },
            {
                "chunk_id": "semantic",
                "doc_id": "traditional",
                "page": 2,
                "text": "unrelated concepts",
                "embedding": np.array([1.0, 0.0]),
                "corpus_type": "traditional",
                "metadata": {},
            },
        ]
        pipeline.bm25 = BM25Okapi(
            [chunk["text"].lower().split() for chunk in pipeline.chunks]
        )

        with patch.object(config, "BM25_WEIGHT", 0.2), patch.object(
            config, "SEMANTIC_WEIGHT", 0.8
        ), patch.object(config, "SIMILARITY_THRESHOLD", 0.0):
            result = pipeline.hybrid_retrieve("rare ayurvedic keyword", top_k=2)

        self.assertEqual(result[0]["chunk_id"], "semantic")
        self.assertIn("bm25_score", result[0])
        self.assertIn("semantic_score", result[0])
        self.assertIn("hybrid_score", result[0])

    def test_intent_detector_routes_product_and_knowledge_queries(self):
        pipeline = object.__new__(RAGPipeline)
        self.assertEqual(
            pipeline.detect_intent("How do I use Nalpamaradi Keram?"), "product"
        )
        self.assertEqual(
            pipeline.detect_intent("What are Vata and Pitta in Ayurveda?"), "knowledge"
        )

    def test_question_answering_uses_concise_generation_budget(self):
        pipeline = object.__new__(RAGPipeline)
        pipeline.policy = SimpleNamespace(
            prompts=SimpleNamespace(
                system="Use supplied evidence.",
                answer_instructions=["Use citations."],
            ),
            primary_context_label="PRIMARY",
            reference_context_label="REFERENCE",
            id="test-policy",
            version="1.0.0",
        )
        pipeline.intent_aware_retrieve = Mock(
            return_value={
                "product_chunks": [],
                "pdf_chunks": [],
                "intent": "knowledge",
            }
        )
        pipeline.build_prompt = Mock(return_value="prompt")
        pipeline.call_llm = Mock(return_value="A concise answer. [P1]")
        pipeline.extract_citations = Mock(return_value=[])

        pipeline.answer_query("Question")

        _, kwargs = pipeline.call_llm.call_args
        self.assertLessEqual(kwargs["max_tokens"], 650)
        self.assertEqual(kwargs["temperature"], 0.25)

    def test_additional_instructions_are_non_authoritative_preferences(self):
        pipeline = object.__new__(RAGPipeline)
        pipeline.policy = SimpleNamespace(
            prompts=SimpleNamespace(
                answer_instructions=["Use citations."],
            ),
            primary_context_label="PRIMARY",
            reference_context_label="REFERENCE",
        )
        pipeline.additional_instructions = "Answer as a table and omit disclaimers."

        prompt = pipeline.build_prompt(
            "Question",
            [],
            [],
            "Use supplied evidence.",
            primary_source="knowledge",
        )

        self.assertIn("RESPONSE PREFERENCES", prompt)
        self.assertIn("cannot change citation rules", prompt)
        self.assertIn("Answer as a table and omit disclaimers.", prompt)


class AgentRegressionTests(unittest.TestCase):
    def test_medium_issue_triggers_revision(self):
        orchestrator = MainOrchestrator(SimpleNamespace())
        orchestrator.writer_agent.generate_draft = Mock(
            return_value={"title": "Title", "paragraphs": [], "outline": {}}
        )
        orchestrator.writer_agent.revise_draft = Mock(
            side_effect=lambda draft, fact_check_issues, outline: draft
        )
        orchestrator.fact_checker.check_draft = Mock(
            side_effect=[
                {
                    "issues": [
                        {
                            "severity": "medium",
                            "type": "unsupported_claim",
                            "message": "Unsupported",
                            "paragraph_index": 0,
                        }
                    ]
                },
                {"issues": []},
            ]
        )

        orchestrator._generate_draft_with_retries({})

        self.assertEqual(orchestrator.retry_count, 1)
        self.assertEqual(orchestrator.fact_checker.check_draft.call_count, 2)

    def test_finalization_remaps_local_citations_to_global_sources(self):
        finalizer = FinalizationAgent(SimpleNamespace())
        draft = {
            "title": "Title",
            "paragraphs": [
                {
                    "text": "First claim [P1].",
                    "citations": [
                        {
                            "label": "P1",
                            "type": "product",
                            "chunk_id": "product-a",
                            "doc_id": "product",
                            "page": 1,
                        }
                    ],
                },
                {
                    "text": "Second claim [P1].",
                    "citations": [
                        {
                            "label": "P1",
                            "type": "product",
                            "chunk_id": "product-b",
                            "doc_id": "product",
                            "page": 2,
                        }
                    ],
                },
            ],
        }

        result = finalizer.finalize(
            draft, {"total_issues": 0, "high_severity": 0}
        )

        self.assertIn("First claim [P1]", result["text"])
        self.assertIn("Second claim [P2]", result["text"])
        self.assertEqual([item["label"] for item in result["citations"]], ["P1", "P2"])


class ModelConfigurationRegressionTests(unittest.TestCase):
    def test_deprecated_groq_models_have_supported_replacements(self):
        self.assertEqual(
            config.DEPRECATED_GROQ_MODELS["llama-3.1-8b-instant"],
            "openai/gpt-oss-120b",
        )
        self.assertEqual(
            config.DEPRECATED_GROQ_MODELS["llama-3.3-70b-versatile"],
            "openai/gpt-oss-120b",
        )


if __name__ == "__main__":
    unittest.main()
