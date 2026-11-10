import unittest

from app.preprocessing.text_cleaner import normalize_text
from app.preprocessing.tokenizer import tokenize


class TestPreprocessing(unittest.TestCase):

    def test_normalization(self):
        result = normalize_text("  WHAT is Machine Learning???  ")
        self.assertEqual(result, "what is machine learning???")

    def test_tokenization(self):
        result = tokenize("what is machine learning?")
        self.assertEqual(
            result,
            ["what", "is", "machine", "learning"]
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)