import tempfile
import unittest
from pathlib import Path

from app.handlers.personal_info_handler import PersonalInfoHandler
from app.memory.personal_memory import PersonalMemory


class TestPersonalInfoHandler(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        memory = PersonalMemory(Path(self.temp_dir.name) / "memory.db")
        self.handler = PersonalInfoHandler(memory)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_store_name(self):
        result = self.handler.process("My name is Alex")
        self.assertEqual(result["operation"], "stored")
        self.assertEqual(self.handler.memory.get_fact("name"), "Alex")

    def test_store_college(self):
        self.handler.process("My college is ABC Institute")
        self.assertEqual(
            self.handler.memory.get_fact("college"), "ABC Institute"
        )

    def test_store_college_from_study_statement(self):
        self.handler.process("I study at ABC Institute")
        self.assertEqual(
            self.handler.memory.get_fact("college"), "ABC Institute"
        )

    def test_store_skills(self):
        self.handler.process("I know Python and Java")
        self.assertEqual(
            self.handler.memory.get_fact("skills"), "Python and Java"
        )

    def test_retrieve_known_fact(self):
        self.handler.process("My name is Alex")
        result = self.handler.process("What is my name?")
        self.assertEqual(result["answer"], "Your name is Alex.")

    def test_missing_fact(self):
        result = self.handler.process("What is my college?")
        self.assertEqual(result["status"], "not_found")
        self.assertFalse(result["has_answer"])

    def test_profile(self):
        self.handler.process("My name is Alex")
        result = self.handler.process("Who am I?")
        self.assertIn("Alex", result["answer"])

    def test_update_fact(self):
        self.handler.process("My name is Alex")
        self.handler.process("My name is Sam")
        self.assertEqual(self.handler.memory.get_fact("name"), "Sam")

    def test_reject_empty_query(self):
        with self.assertRaises(ValueError):
            self.handler.process(" ")


if __name__ == "__main__":
    unittest.main()
