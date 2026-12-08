import unittest

from app.answer_generation.models import (
    AnswerResult,
    SentenceCandidate
)

from app.answer_generation.source_attributor import SourceAttributor


class TestSourceAttributor(unittest.TestCase):

    def setUp(self):
        self.attributor = SourceAttributor()

        self.candidates = [
            SentenceCandidate(
                text="Machine Learning is a subset of Artificial Intelligence.",
                score=1.0,
                query_coverage=1.0,
                chunk_id="chunk_001",
                metadata={"filename": "sample.txt"}
            ),
            SentenceCandidate(
                text="It allows computers to learn patterns from data.",
                score=0.85,
                query_coverage=1.0,
                chunk_id="chunk_002",
                metadata={"filename": "notes.pdf"}
            ),
            SentenceCandidate(
                text="Deep Learning uses artificial neural networks.",
                score=0.70,
                query_coverage=0.5,
                chunk_id="chunk_003",
                metadata={"filename": "other.docx"}
            )
        ]

        self.answer = AnswerResult(
            query="What is machine learning?",
            answer=(
                "Machine Learning is a subset of Artificial Intelligence. "
                "It allows computers to learn patterns from data."
            ),
            sentences=[
                "Machine Learning is a subset of Artificial Intelligence.",
                "It allows computers to learn patterns from data."
            ],
            has_answer=True
        )

    def test_source_identification(self):
        sources = self.attributor.attribute(
            self.answer,
            self.candidates
        )

        self.assertEqual(len(sources), 2)

    def test_filename_identification(self):
        sources = self.attributor.attribute(
            self.answer,
            self.candidates
        )

        filenames = [source.filename for source in sources]

        self.assertIn("sample.txt", filenames)
        self.assertIn("notes.pdf", filenames)

    def test_chunk_id_preservation(self):
        sources = self.attributor.attribute(
            self.answer,
            self.candidates
        )

        chunk_ids = [source.chunk_id for source in sources]

        self.assertIn("chunk_001", chunk_ids)
        self.assertIn("chunk_002", chunk_ids)

    def test_duplicate_source_removal(self):
        duplicate = self.candidates[0]

        sources = self.attributor.attribute(
            self.answer,
            self.candidates + [duplicate]
        )

        self.assertEqual(len(sources), 2)

    def test_unmatched_sentence_is_not_attributed(self):
        answer = AnswerResult(
            query="What is machine learning?",
            answer="Machine Learning is a subset of Artificial Intelligence.",
            sentences=[
                "Machine Learning is a subset of Artificial Intelligence.",
                "This sentence is not in the knowledge base."
            ],
            has_answer=True
        )

        sources = self.attributor.attribute(
            answer,
            self.candidates
        )

        self.assertEqual(len(sources), 1)

    def test_no_answer_returns_empty_sources(self):
        answer = AnswerResult(
            query="Unknown question",
            answer="No answer available.",
            sentences=[],
            has_answer=False
        )

        sources = self.attributor.attribute(
            answer,
            self.candidates
        )

        self.assertEqual(sources, [])

    def test_empty_candidates(self):
        sources = self.attributor.attribute(
            self.answer,
            []
        )

        self.assertEqual(sources, [])

    def test_invalid_answer_result(self):
        with self.assertRaises(TypeError):
            self.attributor.attribute(
                "invalid",
                self.candidates
            )

    def test_invalid_candidates(self):
        with self.assertRaises(TypeError):
            self.attributor.attribute(
                self.answer,
                ["invalid"]
            )



    def test_source_field_fallback(self):
        candidate = SentenceCandidate(
            text="Machine Learning is a subset of Artificial Intelligence.",
            score=1.0,
            query_coverage=1.0,
            chunk_id="chunk_source",
            metadata={"source": "knowledge.pdf"}
        )

        sources = self.attributor.attribute(
            self.answer,
            [candidate]
        )

        self.assertEqual(sources[0].filename, "knowledge.pdf")

    def test_unknown_source_fallback(self):
        candidate = SentenceCandidate(
            text="Machine Learning is a subset of Artificial Intelligence.",
            score=1.0,
            query_coverage=1.0,
            chunk_id="chunk_unknown",
            metadata={}
        )

        sources = self.attributor.attribute(
            self.answer,
            [candidate]
        )

        self.assertEqual(sources[0].filename, "Unknown source")

    def test_invalid_chunk_id(self):
        candidate = SentenceCandidate(
            text="Machine Learning is a subset of Artificial Intelligence.",
            score=1.0,
            query_coverage=1.0,
            chunk_id=" ",
            metadata={"filename": "sample.txt"}
        )

        with self.assertRaises(ValueError):
            self.attributor.attribute(
                self.answer,
                [candidate]
            )

    def test_invalid_metadata_type(self):
        candidate = SentenceCandidate(
            text="Machine Learning is a subset of Artificial Intelligence.",
            score=1.0,
            query_coverage=1.0,
            chunk_id="chunk_invalid",
            metadata=None
        )

        with self.assertRaises(TypeError):
            self.attributor.attribute(
                self.answer,
                [candidate]
            )

    def test_invalid_filename_type(self):
        candidate = SentenceCandidate(
            text="Machine Learning is a subset of Artificial Intelligence.",
            score=1.0,
            query_coverage=1.0,
            chunk_id="chunk_invalid",
            metadata={"filename": 123}
        )

        with self.assertRaises(TypeError):
            self.attributor.attribute(
                self.answer,
                [candidate]
            )

    def test_invalid_answer_sentence_type(self):
        answer = AnswerResult(
            query="What is machine learning?",
            answer="Invalid answer",
            sentences=[123],
            has_answer=True
        )

        with self.assertRaises(TypeError):
            self.attributor.attribute(
                answer,
                self.candidates
            )

    def test_duplicate_chunk_id_is_attributed_once(self):
        duplicate = SentenceCandidate(
            text="It allows computers to learn patterns from data.",
            score=0.90,
            query_coverage=1.0,
            chunk_id="chunk_001",
            metadata={"filename": "duplicate.txt"}
        )

        sources = self.attributor.attribute(
            self.answer,
            self.candidates + [duplicate]
        )

        chunk_ids = [source.chunk_id for source in sources]

        self.assertEqual(
            chunk_ids.count("chunk_001"),
            1
        )


if __name__ == "__main__":
    unittest.main()