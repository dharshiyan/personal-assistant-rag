import tempfile
import unittest
from pathlib import Path

from app.memory.personal_memory import PersonalMemory


class TestPersonalMemory(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "memory.db"
        self.memory = PersonalMemory(self.db_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_store_and_retrieve(self):
        self.memory.set_fact("name", "Alex")
        self.assertEqual(self.memory.get_fact("name"), "Alex")

    def test_update_existing_fact(self):
        self.memory.set_fact("name", "Alex")
        self.memory.set_fact("name", "Sam")
        self.assertEqual(self.memory.get_fact("name"), "Sam")

    def test_persistence_after_reinitialization(self):
        self.memory.set_fact("college", "ABC Institute")
        restored = PersonalMemory(self.db_path)
        self.assertEqual(restored.get_fact("college"), "ABC Institute")

    def test_list_facts(self):
        self.memory.set_fact("name", "Alex")
        self.memory.set_fact("skills", "Python, Java")
        self.assertEqual(
            self.memory.list_facts(),
            {"name": "Alex", "skills": "Python, Java"},
        )

    def test_delete_fact(self):
        self.memory.set_fact("name", "Alex")
        self.assertTrue(self.memory.delete_fact("name"))
        self.assertIsNone(self.memory.get_fact("name"))
        self.assertFalse(self.memory.delete_fact("name"))

    def test_clear(self):
        self.memory.set_fact("name", "Alex")
        self.memory.clear()
        self.assertEqual(self.memory.list_facts(), {})

    def test_invalid_values(self):
        with self.assertRaises(ValueError):
            self.memory.set_fact("name", " ")
        with self.assertRaises(TypeError):
            self.memory.set_fact("name", None)


if __name__ == "__main__":
    unittest.main()
