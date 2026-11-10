import tempfile
import unittest
from pathlib import Path
from app.actions.task_store import TaskStore

class TestTaskStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = TaskStore(Path(self.tmp.name) / "tasks.db")
    def tearDown(self):
        self.tmp.cleanup()
    def test_add_and_list(self):
        task = self.store.add_task("Revise Unit 1")
        self.assertEqual(task["status"], "pending")
        self.assertEqual(len(self.store.list_tasks()), 1)
    def test_persistence(self):
        self.store.add_task("Prepare demo")
        reopened = TaskStore(Path(self.tmp.name) / "tasks.db")
        self.assertEqual(reopened.list_tasks()[0]["title"], "Prepare demo")
    def test_complete(self):
        task = self.store.add_task("Read notes")
        self.assertEqual(self.store.complete_task(task["id"])["status"], "completed")
    def test_delete_by_title(self):
        self.store.add_task("Clean dataset")
        self.assertEqual(self.store.delete_task("Clean dataset")["title"], "Clean dataset")
        self.assertEqual(self.store.list_tasks(), [])
    def test_missing(self):
        self.assertIsNone(self.store.complete_task(999))
    def test_invalid_title(self):
        with self.assertRaises(ValueError):
            self.store.add_task(" ")

if __name__ == "__main__":
    unittest.main()
