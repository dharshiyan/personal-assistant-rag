
import unittest

from app.knowledge_base.chunker import TextChunker


class TestHeadingAwareChunker(unittest.TestCase):

    def test_existing_word_window_behavior(self):
        text = " ".join(f"word{i}" for i in range(12))

        chunks = TextChunker(
            chunk_size=5,
            overlap=2,
        ).split(text)

        self.assertEqual(len(chunks), 4)
        self.assertEqual(len(chunks[0].text.split()), 5)

    def test_overlap_is_preserved(self):
        text = "one two three four five six seven eight"

        chunks = TextChunker(
            chunk_size=5,
            overlap=2,
        ).split(text)

        self.assertEqual(
            chunks[0].text.split()[-2:],
            chunks[1].text.split()[:2],
        )

    def test_markdown_heading_is_preserved(self):
        text = (
            "# Artificial Intelligence\n\n"
            "Artificial Intelligence creates intelligent systems."
        )

        chunks = TextChunker().split(text)

        self.assertEqual(len(chunks), 1)
        self.assertIn("# Artificial Intelligence", chunks[0].text)
        self.assertIn("intelligent systems", chunks[0].text)

    def test_title_heading_is_preserved(self):
        text = (
            "Machine Learning\n\n"
            "Machine Learning allows computers to learn from data."
        )

        chunks = TextChunker().split(text)

        self.assertIn("Machine Learning", chunks[0].text)

    def test_numbered_heading_is_preserved(self):
        text = (
            "1. Natural Language Processing\n\n"
            "NLP enables computers to process human language."
        )

        chunks = TextChunker().split(text)

        self.assertIn(
            "1. Natural Language Processing",
            chunks[0].text,
        )

    def test_sections_are_not_merged(self):
        text = (
            "Artificial Intelligence\n\n"
            "AI creates intelligent systems.\n\n"
            "Machine Learning\n\n"
            "ML learns patterns from data."
        )

        chunks = TextChunker().split(text)

        self.assertEqual(len(chunks), 2)
        self.assertIn("Artificial Intelligence", chunks[0].text)
        self.assertIn("Machine Learning", chunks[1].text)

    def test_paragraph_boundaries_are_preferred(self):
        text = (
            "one two three four five\n\n"
            "six seven eight nine ten"
        )

        chunks = TextChunker(
            chunk_size=6,
            overlap=1,
        ).split(text)

        self.assertEqual(
            chunks[0].text,
            "one two three four five",
        )

    def test_oversized_paragraph_is_split(self):
        text = " ".join(f"word{i}" for i in range(20))

        chunks = TextChunker(
            chunk_size=6,
            overlap=2,
        ).split(text)

        self.assertGreater(len(chunks), 1)

        for chunk in chunks:
            self.assertLessEqual(len(chunk.text.split()), 6)

    def test_word_positions_are_valid(self):
        text = "one two three four five six"

        chunks = TextChunker(
            chunk_size=4,
            overlap=1,
        ).split(text)

        for chunk in chunks:
            self.assertLess(chunk.start_word, chunk.end_word)

    def test_empty_text(self):
        self.assertEqual(TextChunker().split("   "), [])

    def test_invalid_input(self):
        with self.assertRaises(TypeError):
            TextChunker().split(None)

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            TextChunker(chunk_size=5, overlap=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
