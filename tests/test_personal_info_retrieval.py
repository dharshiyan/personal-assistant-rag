
import tempfile
import unittest
from pathlib import Path

from app.memory.personal_memory import PersonalMemory
from app.handlers.personal_info_handler import PersonalInfoHandler

class TestPersonalInfoRetrieval(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        db_path = Path(self.temp_dir.name) / "memory.db"

        self.memory = PersonalMemory(db_path)
        self.handler = PersonalInfoHandler(self.memory)

        self.memory.set_fact("name", "Ajay")
        self.memory.set_fact("college", "SJIT")
        self.memory.set_fact(
            "skills", "Machine learning, deep learning"
        )
        self.memory.set_fact(
            "interests", "Drawing cartoons"
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_retrieve_all(self):
        queries = [
            "show all my details",
            "list all my personal information",
            "what do you remember about me?",
            "tell me everything about myself",
            "show my profile",
        ]

        for query in queries:
            with self.subTest(query=query):
                result = self.handler.process(query)

                self.assertEqual(result["operation"], "retrieve_all")
                self.assertIn("Ajay", result["answer"])
                self.assertIn("SJIT", result["answer"])
                self.assertIn("Machine learning", result["answer"])

    def test_retrieve_specific(self):
        test_cases = [
            ("what is my name?", "Ajay"),
            ("tell me my name", "Ajay"),
            ("which college do I attend?", "SJIT"),
            ("show my skills", "Machine learning"),
            ("what are my hobbies?", "Drawing cartoons"),
        ]

        for query, expected in test_cases:
            with self.subTest(query=query):
                result = self.handler.process(query)

                self.assertEqual(
                    result["operation"], "retrieve_specific"
                )
                self.assertIn(expected, result["answer"])

    def test_missing_fact(self):
        result = self.handler.process("what is my department?")

        self.assertEqual(result["status"], "not_found")
        self.assertFalse(result["has_answer"])

    def test_empty_memory(self):
        self.memory.clear()

        result = self.handler.process("show all my details")

        self.assertEqual(result["operation"], "retrieve_all")
        self.assertFalse(result["has_answer"])
        self.assertIn("don't have", result["answer"].lower())

if __name__ == "__main__":
    unittest.main()