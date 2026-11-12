
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.api_old import app, assistant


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


if __name__ == "__main__":
    unittest.main()
