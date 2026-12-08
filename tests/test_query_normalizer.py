
import unittest

from app.preprocessing.query_normalizer import normalize_query


class TestQueryNormalizer(unittest.TestCase):

    def test_ai_expansion(self):
        self.assertEqual(
            normalize_query("What is AI?"),
            "what is ai artificial intelligence?"
        )

    def test_ml_expansion(self):
        self.assertEqual(
            normalize_query("Explain ML"),
            "explain ml machine learning"
        )

    def test_dl_expansion(self):
        self.assertEqual(
            normalize_query("What is DL?"),
            "what is dl deep learning?"
        )

    def test_nlp_expansion(self):
        self.assertIn(
            "natural language processing",
            normalize_query("Explain NLP")
        )

    def test_multiple_abbreviations(self):
        result = normalize_query("AI and ML and DL")

        self.assertIn("artificial intelligence", result)
        self.assertIn("machine learning", result)
        self.assertIn("deep learning", result)

    def test_case_insensitive_expansion(self):
        self.assertEqual(
            normalize_query("what is ml"),
            "what is ml machine learning"
        )

    def test_unknown_abbreviation_is_preserved(self):
        self.assertEqual(
            normalize_query("Explain XYZ"),
            "explain xyz"
        )

    def test_does_not_expand_inside_words(self):
        self.assertEqual(
            normalize_query("email"),
            "email"
        )

    def test_empty_query(self):
        self.assertEqual(normalize_query(""), "")

    def test_whitespace_normalization(self):
        self.assertEqual(
            normalize_query("  What   is   AI?  "),
            "what is ai artificial intelligence?"
        )

    def test_invalid_input(self):
        with self.assertRaises(TypeError):
            normalize_query(None)

    def test_unicode_normalization(self):
        self.assertEqual(
            normalize_query("ＡＩ"),
            "ai artificial intelligence"
        )


if __name__ == "__main__":
    unittest.main()
