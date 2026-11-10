import tempfile
import unittest
from pathlib import Path
from app.actions.task_store import TaskStore
from app.handlers.action_handler import ActionHandler

class TestActionHandler(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.handler = ActionHandler(TaskStore(Path(self.tmp.name) / "tasks.db"))
    def tearDown(self):
        self.tmp.cleanup()
    def test_add_task(self):
        result = self.handler.process("Add task to revise Unit 1")
        self.assertEqual(result["operation"], "created")
        self.assertEqual(result["task"]["title"], "revise Unit 1")
    def test_remind_me(self):
        self.assertEqual(self.handler.process("Remind me to submit assignment")["operation"], "created")
    def test_list_empty(self):
        self.assertEqual(self.handler.process("List my tasks")["tasks"], [])
    def test_complete(self):
        created = self.handler.process("Create task to prepare slides")
        result = self.handler.process(f"Complete task {created['task']['id']}")
        self.assertEqual(result["task"]["status"], "completed")
    def test_delete(self):
        self.handler.process("Add task to organize files")
        self.assertEqual(self.handler.process("Delete task organize files")["operation"], "deleted")
    def test_unsupported(self):
        self.assertEqual(self.handler.process("Launch a rocket")["status"], "unsupported")
    def test_empty(self):
        self.assertEqual(self.handler.process(" ")["status"], "invalid")

if __name__ == "__main__":
    unittest.main()
