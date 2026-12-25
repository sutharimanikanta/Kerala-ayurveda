import importlib
import unittest

from compliance_rag import config


class PackageStructureTests(unittest.TestCase):
    def test_legacy_modules_alias_packaged_implementations(self):
        for module_name in (
            "config",
            "pdf_processor",
            "product_knowledge",
            "rag_pipeline",
            "agents",
            "orchestrator",
            "utils",
        ):
            with self.subTest(module=module_name):
                legacy = importlib.import_module(module_name)
                packaged = importlib.import_module(f"compliance_rag.{module_name}")
                self.assertIs(legacy, packaged)

    def test_runtime_paths_are_anchored_to_repository(self):
        self.assertTrue(config.DATA_DIR.is_absolute())
        self.assertEqual(config.DATA_DIR, config.PROJECT_ROOT / "data")

    def test_public_summary_does_not_expose_api_key(self):
        summary = config.get_config_summary()
        serialized = repr(summary).lower()
        self.assertNotIn("groq_api_key", serialized)
        if config.GROQ_API_KEY:
            self.assertNotIn(config.GROQ_API_KEY.lower(), serialized)


if __name__ == "__main__":
    unittest.main()
