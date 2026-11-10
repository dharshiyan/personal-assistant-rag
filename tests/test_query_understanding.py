
import unittest

from app.query_understanding.query_router import QueryRouter


class TestQueryUnderstanding(unittest.TestCase):

    def setUp(self):
        """Create a fresh QueryRouter for each test."""
        self.router = QueryRouter()

    # 1. Intent detection and routing tests

    def test_greeting(self):
        result = self.router.analyze("hello", "hello")

        self.assertEqual(result.intent, "GREETING")
        self.assertEqual(result.route, "RULE_BASED")

    def test_small_talk(self):
        query = "how are you?"

        result = self.router.analyze(query, query)

        self.assertEqual(result.intent, "SMALL_TALK")
        self.assertEqual(result.route, "RULE_BASED")

    def test_personal_information(self):
        query = "who am i?"

        result = self.router.analyze(query, query)

        self.assertEqual(result.intent, "PERSONAL_INFO")
        self.assertEqual(result.route, "PERSONAL_RAG")

    def test_time_query(self):
        query = "what time is it?"

        result = self.router.analyze(query, query)

        self.assertEqual(result.intent, "TIME_QUERY")
        self.assertEqual(result.route, "SYSTEM_UTILITY")

    def test_knowledge_query(self):
        query = "what is artificial intelligence?"

        result = self.router.analyze(query, query)

        self.assertEqual(result.intent, "KNOWLEDGE")
        self.assertEqual(result.route, "GENERAL_RAG")

    def test_explain_query(self):
        query = "explain machine learning"

        result = self.router.analyze(query, query)

        self.assertEqual(result.intent, "KNOWLEDGE")
        self.assertEqual(result.route, "GENERAL_RAG")

    def test_action_query(self):
        query = "open my notes"

        result = self.router.analyze(query, query)

        self.assertEqual(result.intent, "ACTION")
        self.assertEqual(result.route, "ACTION_HANDLER")

    def test_unknown_query(self):
        query = "asdfxyz"

        result = self.router.analyze(query, query)

        self.assertEqual(result.intent, "UNKNOWN")
        self.assertEqual(result.route, "FALLBACK")

    # 2. Entity extraction tests

    def test_entity_extraction(self):
        query = "Explain machine learning on 2026-11-01 at 10:30"

        result = self.router.analyze(query, query)

        self.assertIn("machine", result.entities["keywords"])
        self.assertIn("learning", result.entities["keywords"])
        self.assertIn("2026-11-01", result.entities["dates"])
        self.assertIn("10:30", result.entities["times"])

    def test_quoted_term_extraction(self):
        query = 'Explain "Natural Language Processing"'

        result = self.router.analyze(query, query)

        self.assertIn(
            "Natural Language Processing",
            result.entities["quoted_terms"]
        )

    # 3. Empty query test

    def test_empty_query(self):
        result = self.router.analyze("", "")

        self.assertEqual(result.intent, "UNKNOWN")
        self.assertEqual(result.route, "FALLBACK")
        self.assertEqual(result.confidence, 0.0)

    # 4. Invalid input test

    def test_invalid_input(self):
        with self.assertRaises(TypeError):
            self.router.analyze(None, None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
