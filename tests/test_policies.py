import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from compliance_rag.agents import FactCheckerAgent
from compliance_rag.policies import PolicyRegistry, resolve_policy
from compliance_rag.rag_pipeline import RAGPipeline


class PolicyPackTests(unittest.TestCase):
    def test_sample_packs_are_valid_and_discoverable(self):
        registry = PolicyRegistry()

        self.assertEqual(
            {pack.id for pack in registry.list()},
            {"healthcare-ayurveda", "financial-demo", "legal-demo"},
        )
        self.assertTrue(all(pack.rules for pack in registry.list()))

    def test_invalid_regex_is_rejected(self):
        invalid_pack = """\
id: invalid
version: 1.0.0
display_name: Invalid
domain: test
description: Invalid policy fixture
primary_terms: [example]
prompts:
  system: System
  outline: Outline
  writer: Writer
  revision: Revision
  answer_instructions: [Use sources]
intent_rules:
  - intent: product
    terms: [example]
claim_keywords: [contains]
rules:
  - id: broken
    severity: high
    patterns: ['(']
    message: Broken
"""
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "invalid.yaml").write_text(invalid_pack, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid regular expression"):
                PolicyRegistry(directory)

    def test_default_ayurveda_intent_behavior_is_preserved(self):
        pipeline = object.__new__(RAGPipeline)
        pipeline.policy = resolve_policy("healthcare-ayurveda")

        self.assertEqual(
            pipeline.detect_intent("How do I use Nalpamaradi Keram?"), "product"
        )
        self.assertEqual(
            pipeline.detect_intent("What are Vata and Pitta in Ayurveda?"),
            "knowledge",
        )

    def test_financial_pack_routes_financial_terms(self):
        pipeline = object.__new__(RAGPipeline)
        pipeline.policy = resolve_policy("financial-demo")

        self.assertEqual(
            pipeline.detect_intent("What fees apply to this account?"), "product"
        )
        self.assertIn(
            "financial-information",
            pipeline._get_policy().prompts.system,
        )

    def test_fact_checker_uses_selected_pack_rules(self):
        policy = resolve_policy("financial-demo")
        rag = SimpleNamespace(_get_policy=lambda: policy)
        checker = FactCheckerAgent(rag)
        draft = {
            "paragraphs": [
                {"text": "This account has guaranteed returns and is risk-free."}
            ]
        }

        issues = checker._check_medical_claims(draft)

        self.assertEqual(len(issues), 2)
        self.assertTrue(all(issue["type"].startswith("policy_rule_") for issue in issues))
        self.assertTrue(all(issue["severity"] == "high" for issue in issues))


if __name__ == "__main__":
    unittest.main()
