
import unittest

from app.conversation.reference_resolver import ReferenceResolver


class TestReferenceResolver(unittest.TestCase):

    def setUp(self):
        self.resolver = ReferenceResolver()
        self.topic = "machine learning"

    def test_resolve_its_applications(self):
        result = self.resolver.resolve(
            "What are its applications?",
            self.topic,
        )
        self.assertEqual(
            result,
            "what are the applications of machine learning?"
        )

    def test_resolve_its_features(self):
        result = self.resolver.resolve(
            "Explain its features.",
            self.topic,
        )
        self.assertEqual(
            result,
            "explain the features of machine learning."
        )

    def test_resolve_its_purpose(self):
        result = self.resolver.resolve(
            "What is its purpose?",
            self.topic,
        )
        self.assertEqual(
            result,
            "what is the purpose of machine learning?"
        )

    def test_resolve_explain_it(self):
        result = self.resolver.resolve(
            "Explain it.",
            self.topic,
        )
        self.assertEqual(result, "explain machine learning.")

    def test_resolve_tell_me_about_it(self):
        result = self.resolver.resolve(
            "Tell me about it.",
            self.topic,
        )
        self.assertEqual(
            result,
            "tell me about machine learning."
        )

    def test_resolve_of_it(self):
        result = self.resolver.resolve(
            "What are the applications of it?",
            self.topic,
        )
        self.assertEqual(
            result,
            "what are the applications of machine learning?"
        )

    def test_resolve_demonstrative(self):
        result = self.resolver.resolve(
            "What is this?",
            self.topic,
        )
        self.assertEqual(
            result,
            "what is machine learning?"
        )

    def test_unrelated_query_unchanged(self):
        query = "What is artificial intelligence?"
        result = self.resolver.resolve(query, self.topic)

        self.assertEqual(result, query)

    def test_missing_topic(self):
        query = "What are its applications?"
        result = self.resolver.resolve(query, None)

        self.assertEqual(result, query)

    def test_empty_query(self):
        result = self.resolver.resolve("", self.topic)
        self.assertEqual(result, "")

    def test_invalid_query(self):
        with self.assertRaises(TypeError):
            self.resolver.resolve(123, self.topic)

    def test_invalid_topic(self):
        with self.assertRaises(TypeError):
            self.resolver.resolve("Explain it", 123)

    
    def test_resolve_complex_reference(self):
        result = self.resolver.resolve(
            "Can you explain the advantages of it?",
            self.topic,
        )
        self.assertEqual(
            result,
            "can you explain the advantages of machine learning?",
        )

    def test_resolve_about_that(self):
        result = self.resolver.resolve(
            "What about that?",
            self.topic,
        )
        self.assertEqual(
            result,
            "what about machine learning?",
        )

    def test_resolve_plural_reference(self):
        result = self.resolver.resolve(
            "What are the applications of them?",
            self.topic,
        )
        self.assertEqual(
            result,
            "what are the applications of machine learning?",
        )

    def test_unmatched_query_preserves_original_case(self):
        query = "How DOES Python work?"
        result = self.resolver.resolve(query, self.topic)
        self.assertEqual(result, query)

    def test_resolve_without_final_punctuation(self):
        result = self.resolver.resolve(
            "Explain it",
            self.topic,
        )
        self.assertEqual(result, "explain machine learning")

    def test_whitespace_query(self):
        result = self.resolver.resolve("   ", self.topic)
        self.assertEqual(result, "")

    
    def test_whitespace_topic(self):
        query = "What are its applications?"
        result = self.resolver.resolve(query, "   ")
        self.assertEqual(result, query)

    def test_case_insensitive_reference(self):
        result = self.resolver.resolve(
            "WHAT ARE ITS APPLICATIONS?",
            self.topic,
        )
        self.assertEqual(
            result,
            "what are the applications of machine learning?",
        )


if __name__ == "__main__":
    unittest.main()
