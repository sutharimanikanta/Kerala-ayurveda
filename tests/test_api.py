import copy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from compliance_rag.api.app import create_app
from compliance_rag.policies import PolicyRegistry


class FakePipeline:
    def __init__(self, pdf_paths=None):
        self.chunks = []
        self.policy = None
        self.uploaded_paths = pdf_paths or []

    def for_policy(self, policy, additional_instructions=None):
        scoped = copy.copy(self)
        scoped.policy = policy
        scoped.additional_instructions = additional_instructions or ""
        return scoped

    def get_knowledge_stats(self):
        return {
            "total_chunks": 4,
            "product_chunks": 1,
            "pdf_chunks": 3,
            "by_section": {},
            "by_language": {},
            "by_corpus_type": {},
            "is_persistent": True,
            "processed_files": ["approved_reference"],
        }

    @classmethod
    def reset_persisted_corpus(cls, remove_files=False):
        return True

    def answer_query(self, query, use_product_direct=None):
        return {
            "query": query,
            "answer": "Grounded answer [P1].",
            "citations": [
                {
                    "label": "P1",
                    "type": "product",
                    "chunk_id": "primary-1",
                    "doc_id": "primary",
                    "page": 1,
                    "section": "overview",
                }
            ],
            "product_chunks": [
                {
                    "chunk_id": "primary-1",
                    "doc_id": "primary",
                    "page": 1,
                    "text": "Grounded source",
                    "corpus_type": "product",
                    "language": "english",
                    "section": "overview",
                    "similarity": 0.9,
                    "semantic_score": 0.95,
                    "bm25_score": 0.5,
                    "hybrid_score": 0.8,
                }
            ],
            "pdf_chunks": [],
            "retrieval_mode": "product_direct",
            "intent": "product",
            "policy_pack": {
                "id": self.policy.id,
                "version": self.policy.version,
            },
        }


class FakeRuntime:
    def __init__(self, ready=True):
        self.ready = ready
        self.status = "ok" if ready else "unavailable"
        self.detail = None if ready else "test initialization failure"
        self.registry = PolicyRegistry()
        self.pipeline = FakePipeline() if ready else None

    def initialize(self):
        return None

    def close(self):
        self.ready = False


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app(FakeRuntime)
        self.client = TestClient(self.app)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)

    def test_health_and_policy_discovery(self):
        live = self.client.get("/health/live")
        ready = self.client.get("/health/ready")
        policies = self.client.get("/v1/policy-packs")

        self.assertEqual(live.status_code, 200)
        self.assertEqual(ready.status_code, 200)
        self.assertEqual(policies.status_code, 200)
        self.assertIn("X-Request-ID", live.headers)
        self.assertEqual(len(policies.json()["items"]), 3)

    def test_query_returns_validated_trace_and_sources(self):
        response = self.client.post(
            "/v1/query",
            json={
                "query": "How do I use the product?",
                "policy_pack": "healthcare-ayurveda",
            },
        )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["result"]["policy_pack"]["id"], "healthcare-ayurveda")
        self.assertEqual(body["result"]["citations"][0]["label"], "P1")
        self.assertTrue(all("elapsed_ms" in event for event in body["execution_trace"]))

    def test_unknown_policy_is_not_accepted(self):
        response = self.client.post(
            "/v1/query",
            json={"query": "Question", "policy_pack": "does-not-exist"},
        )

        self.assertEqual(response.status_code, 404)

    def test_request_validation_rejects_unknown_fields(self):
        response = self.client.post(
            "/v1/query",
            json={
                "query": "Question",
                "policy_pack": "healthcare-ayurveda",
                "unsafe_internal_option": True,
            },
        )

        self.assertEqual(response.status_code, 422)

    def test_readiness_fails_closed(self):
        app = create_app(lambda: FakeRuntime(ready=False))
        with TestClient(app) as client:
            ready = client.get("/health/ready")
            query = client.post(
                "/v1/query",
                json={
                    "query": "Question",
                    "policy_pack": "healthcare-ayurveda",
                },
            )

        self.assertEqual(ready.status_code, 503)
        self.assertEqual(query.status_code, 503)

    def test_generation_response_contract(self):
        workflow_result = {
            "mode": "content_generation",
            "outline": {"title": "Draft", "sections": []},
            "fact_check": {"issues": [], "total_issues": 0, "high_severity": 0},
            "final_output": {
                "text": "Draft",
                "citations": [],
                "status": "ready_for_review",
                "notes_for_editor": [],
                "fact_check_summary": {"total_issues": 0, "high_severity": 0},
            },
            "execution_trace": [],
            "total_retries": 0,
        }
        orchestrator = SimpleNamespace(execute_workflow=lambda *args: workflow_result)
        with patch(
            "compliance_rag.api.app.MainOrchestrator", return_value=orchestrator
        ):
            response = self.client.post(
                "/v1/generate",
                json={
                    "brief": "Explain the product from approved sources.",
                    "policy_pack": "healthcare-ayurveda",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["final_output"]["status"], "ready_for_review")

    @patch("compliance_rag.api.app.config.ENABLE_DOCUMENT_UPLOAD", True)
    @patch("compliance_rag.api.app.config.ADMIN_API_TOKEN", "test-admin-token")
    def test_document_management_requires_admin_token(self):
        missing = self.client.get("/v1/corpus")
        invalid = self.client.get(
            "/v1/corpus", headers={"X-Admin-Token": "wrong"}
        )

        self.assertEqual(missing.status_code, 401)
        self.assertEqual(invalid.status_code, 401)

    @patch("compliance_rag.api.app.config.ENABLE_DOCUMENT_UPLOAD", True)
    @patch("compliance_rag.api.app.config.ADMIN_API_TOKEN", "test-admin-token")
    @patch("compliance_rag.api.app.config.PDF_DIR")
    def test_pdf_upload_validates_signature(self, pdf_dir):
        response = self.client.post(
            "/v1/documents",
            headers={"X-Admin-Token": "test-admin-token"},
            files={"file": ("not-a-pdf.pdf", b"plain text", "application/pdf")},
        )

        self.assertEqual(response.status_code, 415)
        pdf_dir.__truediv__.assert_not_called()

    @patch("compliance_rag.api.app.config.ENABLE_DOCUMENT_UPLOAD", True)
    @patch("compliance_rag.api.app.config.ADMIN_API_TOKEN", "test-admin-token")
    def test_valid_pdf_upload_reloads_corpus(self):
        with self.subTest("upload"):
            from tempfile import TemporaryDirectory

            with TemporaryDirectory() as directory:
                with patch(
                    "compliance_rag.api.app.config.PDF_DIR", Path(directory)
                ):
                    response = self.client.post(
                        "/v1/documents",
                        headers={"X-Admin-Token": "test-admin-token"},
                        files={
                            "file": (
                                "reference.pdf",
                                b"%PDF-1.4\n%%EOF",
                                "application/pdf",
                            )
                        },
                    )

                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json()["filename"], "reference.pdf")
                    self.assertTrue(Path(directory, "reference.pdf").exists())


if __name__ == "__main__":
    unittest.main()
