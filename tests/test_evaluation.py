"""
Unit tests for Milestone M9 Information Retrieval Evaluation Framework.
"""

import unittest
import json
from pathlib import Path
from eval.run_eval import is_document_relevant
from backend.text_preprocessor import ArabicTextPreprocessor


class TestEvaluationFramework(unittest.TestCase):

    def setUp(self):
        self.preprocessor = ArabicTextPreprocessor()
        self.queries_path = Path("eval/queries.json")
        self.results_path = Path("eval/results.json")
        self.report_path = Path("eval/eval_report.md")

    def test_queries_json_validity(self):
        """Test queries.json structure and required fields."""
        self.assertTrue(self.queries_path.exists(), "queries.json must exist")
        with open(self.queries_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertIn("queries", data)
        self.assertGreaterEqual(len(data["queries"]), 5)
        for q in data["queries"]:
            self.assertIn("query_id", q)
            self.assertIn("query", q)
            self.assertIn("type", q)
            self.assertIn("target_keywords", q)
            self.assertIn("expected_document_titles", q)

    def test_is_document_relevant_exact_match(self):
        """Test relevance matching with exact and normalized titles."""
        is_rel = is_document_relevant(
            result_title="مقدمة في الذكاء الاصطناعي والتعلم العميق",
            result_text="هذا النص يشرح خوارزميات التعلم العميق والشبكات العصبية",
            expected_titles=["الذكاء الاصطناعي والتعلم العميق"],
            target_keywords=["الذكاء الاصطناعي", "التعلم العميق"],
            preprocessor=self.preprocessor
        )
        self.assertTrue(is_rel)

    def test_is_document_relevant_negative(self):
        """Test non-relevant document detection."""
        is_rel = is_document_relevant(
            result_title="شهادة دورة تدريبية",
            result_text="نص عام عن الادارة وتطوير الذات",
            expected_titles=["الذكاء الاصطناعي والتعلم العميق"],
            target_keywords=["الشبكات العصبية", "التعلم العميق"],
            preprocessor=self.preprocessor
        )
        self.assertFalse(is_rel)

    def test_benchmark_outputs_exist(self):
        """Verify that evaluation outputs are generated properly."""
        self.assertTrue(self.results_path.exists(), "results.json should exist after running evaluation")
        self.assertTrue(self.report_path.exists(), "eval_report.md should exist after running evaluation")


if __name__ == "__main__":
    unittest.main()
