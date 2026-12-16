import tempfile
from pathlib import Path

import app.api as api_module

from app.main import PersonalAssistantPipeline
from app.handlers.action_handler import ActionHandler
from app.actions.task_store import TaskStore

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.api import app, assistant


class TestPersonalAssistantAPI(unittest.TestCase):

    def setUp(self):
        self.client = TestClient(app)

    def test_root_endpoint(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn("docs", response.json())

    def test_health_endpoint(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "healthy")

    @patch.object(assistant, "process_query")
    def test_chat_success(self, mock_process):
        expected = {
            "status": "success",
            "answer": "Hello! How can I help you today?",
            "has_answer": True,
        }
        mock_process.return_value = expected

        response = self.client.post(
            "/chat",
            json={"query": "Hello"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), expected)
        mock_process.assert_called_once_with("Hello")

    @patch.object(assistant, "process_query")
    def test_chat_strips_whitespace(self, mock_process):
        mock_process.return_value = {
            "status": "success",
            "answer": "Hello!",
        }

        response = self.client.post(
            "/chat",
            json={"query": "  Hello  "},
        )

        self.assertEqual(response.status_code, 200)
        mock_process.assert_called_once_with("Hello")

    def test_chat_empty_query(self):
        response = self.client.post(
            "/chat",
            json={"query": ""},
        )

        self.assertEqual(response.status_code, 422)

    def test_chat_whitespace_query(self):
        response = self.client.post(
            "/chat",
            json={"query": "   "},
        )

        self.assertEqual(response.status_code, 422)

    def test_chat_missing_query(self):
        response = self.client.post("/chat", json={})

        self.assertEqual(response.status_code, 422)

    def test_chat_query_too_long(self):
        response = self.client.post(
            "/chat",
            json={"query": "a" * 5001},
        )

        self.assertEqual(response.status_code, 422)

    @patch.object(assistant, "process_query")
    def test_chat_file_not_found(self, mock_process):
        mock_process.side_effect = FileNotFoundError(
            "Required index unavailable"
        )

        response = self.client.post(
            "/chat",
            json={"query": "machine learning"},
        )

        self.assertEqual(response.status_code, 503)

    @patch.object(assistant, "process_query")
    def test_chat_invalid_value(self, mock_process):
        mock_process.side_effect = ValueError("Invalid input")

        response = self.client.post(
            "/chat",
            json={"query": "test"},
        )

        self.assertEqual(response.status_code, 422)


    def test_chat_persists_conversation_turn_exactly_once(self):
        expected = {
            "status": "success",
            "answer": "Artificial intelligence enables machines to perform intelligent tasks.",
            "has_answer": True,
        }
        query = "What is artificial intelligence?"

        with patch.object(
            assistant,
            "_process_query",
            return_value=expected,
        ) as mock_internal, patch.object(
            assistant.conversation_context,
            "add_turn",
        ) as mock_add_turn:

            response = self.client.post(
                "/chat",
                json={"query": query},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), expected)

        # Internal pipeline executes once.
        mock_internal.assert_called_once_with(query)

        # Conversation turn is persisted exactly once.
        mock_add_turn.assert_called_once_with(
            query,
            expected["answer"],
        )


class TestPersonalAssistantAPIIntegration(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.temp_dir.name)

        task_store = TaskStore(
            db_path=self.data_dir / "tasks.db"
        )

        action_handler = ActionHandler(store=task_store)

        self.test_assistant = PersonalAssistantPipeline(
            conversation_db_path=self.data_dir / "conversations.db",
            personal_memory_db_path=self.data_dir / "personal_memory.db",
            action_handler=action_handler,
        )

        self.assistant_patch = patch.object(
            api_module,
            "assistant",
            self.test_assistant,
        )
        self.assistant_patch.start()

        self.client = TestClient(app)

    def tearDown(self):
        self.assistant_patch.stop()
        self.temp_dir.cleanup()

    # -------------------------------
    # Frontend delivery
    # -------------------------------

    def test_ui_endpoint(self):
        response = self.client.get("/ui")

        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])

    def test_static_javascript_endpoint(self):
        response = self.client.get("/static/js/app.js")

        self.assertEqual(response.status_code, 200)

    def test_static_css_endpoint(self):
        response = self.client.get("/static/css/style.css")

        self.assertEqual(response.status_code, 200)

    # -------------------------------
    # Personal memory API
    # -------------------------------

    def test_memory_create_and_retrieve(self):
        response = self.client.post(
            "/api/memory",
            json={
                "fact_key": "test_skill",
                "fact_value": "Python",
            },
        )

        self.assertEqual(response.status_code, 200)

        response = self.client.get("/api/memory")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["facts"]["test_skill"],
            "Python",
        )

    def test_memory_delete(self):
        self.client.post(
            "/api/memory",
            json={
                "fact_key": "test_skill",
                "fact_value": "Python",
            },
        )

        response = self.client.delete(
            "/api/memory/test_skill"
        )

        self.assertEqual(response.status_code, 200)

        response = self.client.get("/api/memory")

        self.assertNotIn(
            "test_skill",
            response.json()["facts"],
        )

    def test_memory_delete_missing_fact(self):
        response = self.client.delete(
            "/api/memory/nonexistent_fact"
        )

        self.assertEqual(response.status_code, 404)

    # -------------------------------
    # Task management API
    # -------------------------------

    def test_task_create_and_retrieve(self):
        response = self.client.post(
            "/api/tasks",
            json={"title": "Complete integration tests"},
        )

        self.assertEqual(response.status_code, 200)

        task = response.json()["task"]
        self.assertEqual(
            task["title"],
            "Complete integration tests",
        )

        response = self.client.get("/api/tasks")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()["tasks"]), 1)

    def test_task_complete(self):
        create_response = self.client.post(
            "/api/tasks",
            json={"title": "Test task completion"},
        )

        task_id = create_response.json()["task"]["id"]

        response = self.client.patch(
            f"/api/tasks/{task_id}/complete"
        )

        self.assertEqual(response.status_code, 200)

        tasks = self.client.get("/api/tasks").json()["tasks"]
        self.assertEqual(tasks[0]["status"], "completed")

    def test_task_delete(self):
        create_response = self.client.post(
            "/api/tasks",
            json={"title": "Task to delete"},
        )

        task_id = create_response.json()["task"]["id"]

        response = self.client.delete(
            f"/api/tasks/{task_id}"
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            self.client.get("/api/tasks").json()["tasks"],
            [],
        )

    def test_task_delete_missing(self):
        response = self.client.delete("/api/tasks/99999")

        self.assertEqual(response.status_code, 404)

    # -------------------------------
    # Conversation API
    # -------------------------------

    def test_conversation_create_and_list(self):
        response = self.client.post("/api/conversations")

        self.assertEqual(response.status_code, 200)

        conversation_id = response.json()["conversation_id"]

        response = self.client.get("/api/conversations")

        self.assertEqual(response.status_code, 200)

        conversation_ids = [
            item["conversation_id"]
            for item in response.json()["conversations"]
        ]

        self.assertIn(conversation_id, conversation_ids)

    def test_conversation_chat_and_history(self):
        create_response = self.client.post(
            "/api/conversations"
        )

        conversation_id = create_response.json()["conversation_id"]

        chat_response = self.client.post(
            "/chat",
            json={"query": "Hello"},
        )

        self.assertEqual(chat_response.status_code, 200)

        history_response = self.client.get(
            f"/api/conversations/{conversation_id}"
        )

        self.assertEqual(history_response.status_code, 200)
        self.assertEqual(len(history_response.json()["turns"]), 1)


    def test_conversation_chat_targets_requested_conversation(self):
        conversation_a = self.client.post(
            "/api/conversations"
        ).json()["conversation_id"]

        conversation_b = self.client.post(
            "/api/conversations"
        ).json()["conversation_id"]

        response_a = {
            "status": "success",
            "answer": "Answer belonging to conversation A.",
        }
        response_b = {
            "status": "success",
            "answer": "Answer belonging to conversation B.",
        }

        with patch.object(
            self.test_assistant,
            "_process_query",
            side_effect=[response_a, response_b],
        ):
            result_a = self.client.post(
                "/chat",
                json={
                    "query": "Message for A",
                    "conversation_id": conversation_a,
                },
            )

            result_b = self.client.post(
                "/chat",
                json={
                    "query": "Message for B",
                    "conversation_id": conversation_b,
                },
            )

        self.assertEqual(result_a.status_code, 200)
        self.assertEqual(result_b.status_code, 200)

        history_a = self.client.get(
            f"/api/conversations/{conversation_a}"
        ).json()["turns"]

        history_b = self.client.get(
            f"/api/conversations/{conversation_b}"
        ).json()["turns"]

        self.assertEqual(len(history_a), 1)
        self.assertEqual(len(history_b), 1)

        self.assertEqual(history_a[0]["query"], "Message for A")
        self.assertEqual(
            history_a[0]["answer"],
            response_a["answer"],
        )

        self.assertEqual(history_b[0]["query"], "Message for B")
        self.assertEqual(
            history_b[0]["answer"],
            response_b["answer"],
        )

    def test_chat_with_invalid_conversation_id(self):
        response = self.client.post(
            "/chat",
            json={
                "query": "Hello",
                "conversation_id": "invalid-conversation-id",
            },
        )

        self.assertEqual(response.status_code, 404)


    def test_conversation_delete(self):
        create_response = self.client.post(
            "/api/conversations"
        )

        conversation_id = create_response.json()["conversation_id"]

        response = self.client.delete(
            f"/api/conversations/{conversation_id}"
        )

        self.assertEqual(response.status_code, 200)

    def test_conversation_history_missing(self):
        response = self.client.get(
            "/api/conversations/nonexistent-conversation"
        )

        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
