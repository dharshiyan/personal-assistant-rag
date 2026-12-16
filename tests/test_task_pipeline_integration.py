
import tempfile
import unittest
from pathlib import Path

from app.main import PersonalAssistantPipeline
from app.handlers.action_handler import ActionHandler
from app.actions.task_store import TaskStore


class TestTaskPipelineIntegration(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base_path = Path(self.temp_dir.name)

        task_store = TaskStore(
            db_path=self.base_path / "tasks.db"
        )

        self.pipeline = PersonalAssistantPipeline(
            conversation_db_path=self.base_path / "conversations.db",
            personal_memory_db_path=self.base_path / "personal_memory.db",
            action_handler=ActionHandler(store=task_store),
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_create_task_through_pipeline(self):
        result = self.pipeline.process_query(
            "Add task to complete machine learning assignment"
        )

        self.assertEqual(result["status"], "success")
        self.assertTrue(result["has_answer"])
        self.assertIsNotNone(result.get("action_task"))

    def test_list_tasks_through_pipeline(self):
        self.pipeline.process_query(
            "Add task to complete machine learning assignment"
        )

        result = self.pipeline.process_query("List my tasks")

        self.assertEqual(result["status"], "success")
        self.assertTrue(result["has_answer"])
        self.assertTrue(result.get("action_tasks"))

    def test_complete_task_through_pipeline(self):
        created = self.pipeline.process_query(
            "Add task to complete machine learning assignment"
        )

        task = created["action_task"]
        task_id = task["id"]

        result = self.pipeline.process_query(
            f"Complete task {task_id}"
        )

        self.assertEqual(result["status"], "success")
        self.assertTrue(result["has_answer"])

    def test_delete_task_through_pipeline(self):
        created = self.pipeline.process_query(
            "Add task to complete machine learning assignment"
        )

        task_id = created["action_task"]["id"]

        result = self.pipeline.process_query(
            f"Delete task {task_id}"
        )

        self.assertEqual(result["status"], "success")
        self.assertTrue(result["has_answer"])


if __name__ == "__main__":
    unittest.main()
