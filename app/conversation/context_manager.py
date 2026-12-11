
from dataclasses import dataclass
from collections import deque
from pathlib import Path
import re
import sqlite3
from contextlib import contextmanager
import uuid

@dataclass
class ConversationTurn:
    query: str
    answer: str
    topic: str | None = None


class ConversationContextManager:
    """Maintains conversation context with optional SQLite persistence."""

    def __init__(
        self,
        max_history: int = 10,
        db_path: str | None = None,
        conversation_id: str = "default",
    ):
        if (
            not isinstance(max_history, int)
            or isinstance(max_history, bool)
            or max_history < 1
        ):
            raise ValueError("max_history must be a positive integer")

        if db_path is not None and not isinstance(db_path, (str, Path)):
            raise TypeError("db_path must be a string or Path")

        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise ValueError("conversation_id must be a non-empty string")

        self.max_history = max_history
        self.history = deque(maxlen=max_history)
        self.current_topic = None

        self.db_path = str(db_path) if db_path is not None else None
        self.conversation_id = conversation_id

        if self.db_path is not None:
            Path(self.db_path).parent.mkdir(
                parents=True,
                exist_ok=True,
            )
            self._initialize_database()
            self._load_conversation()

    @contextmanager
    def _connect(self):
        """Create and safely close a SQLite connection."""

        connection = sqlite3.connect(self.db_path)

        try:
            connection.execute("PRAGMA foreign_keys = ON")

            yield connection

            connection.commit()

        except BaseException:
            connection.rollback()
            raise

        finally:
            connection.close()

    def _initialize_database(self):
        """Create conversation tables if they do not exist."""

        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    current_topic TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    query TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    topic TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(conversation_id)
                        ON DELETE CASCADE
                )
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_conversation_turns_conversation
                ON conversation_turns(conversation_id, id)
                """
            )

            connection.execute(
                """
                INSERT OR IGNORE INTO conversations (conversation_id)
                VALUES (?)
                """,
                (self.conversation_id,),
            )

    def _load_conversation(self):
        """Restore recent turns and the current topic from SQLite."""

        with self._connect() as connection:
            conversation = connection.execute(
                """
                SELECT current_topic
                FROM conversations
                WHERE conversation_id = ?
                """,
                (self.conversation_id,),
            ).fetchone()

            self.current_topic = conversation[0] if conversation else None

            rows = connection.execute(
                """
                SELECT query, answer, topic
                FROM conversation_turns
                WHERE conversation_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (self.conversation_id, self.max_history),
            ).fetchall()

        # Reverse so the oldest of the selected turns comes first.
        for query, answer, topic in reversed(rows):
            self.history.append(
                ConversationTurn(
                    query=query,
                    answer=answer,
                    topic=topic,
                )
            )

    @staticmethod
    def extract_topic(query: str) -> str | None:
        patterns = [
            r"what is (.+?)[?.!]*$",
            r"who is (.+?)[?.!]*$",
            r"explain (.+?)[?.!]*$",
            r"define (.+?)[?.!]*$",
            r"tell me about (.+?)[?.!]*$",
        ]

        query = query.strip().lower()

        for pattern in patterns:
            match = re.search(pattern, query)

            if match:
                topic = match.group(1).strip()

                reference_words = (
                    "it",
                    "its",
                    "this",
                    "that",
                    "these",
                    "those",
                    "them",
                    "their",
                )

                first_word = topic.split()[0] if topic else ""

                if first_word in reference_words:
                    return None

                return topic if topic else None

        return None

    def add_turn(self, query: str, answer: str) -> None:
        """Save a completed conversation turn."""

        if not isinstance(query, str):
            raise TypeError("Query must be a string")

        if not isinstance(answer, str):
            raise TypeError("Answer must be a string")

        topic = self.extract_topic(query)

        if topic:
            self.current_topic = topic

        turn = ConversationTurn(
            query=query,
            answer=answer,
            topic=self.current_topic,
        )

        if self.db_path is not None:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO conversation_turns
                    (conversation_id, query, answer, topic)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        self.conversation_id,
                        query,
                        answer,
                        self.current_topic,
                    ),
                )

                connection.execute(
                    """
                    UPDATE conversations
                    SET current_topic = ?,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE conversation_id = ?
                    """,
                    (self.current_topic, self.conversation_id),
                )

        self.history.append(turn)

    def get_history(self) -> list[ConversationTurn]:
        """Return recent conversation turns."""

        return list(self.history)

    def get_current_topic(self) -> str | None:
        """Return the most recently identified topic."""

        return self.current_topic


    def create_conversation(self) -> str:
        """Create a new conversation and make it active."""

        if self.db_path is None:
            raise RuntimeError(
                "SQLite persistence is required for conversation management"
            )

        conversation_id = str(uuid.uuid4())

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO conversations (conversation_id)
                VALUES (?)
                """,
                (conversation_id,),
            )

        self.switch_conversation(conversation_id)

        return conversation_id

    def switch_conversation(self, conversation_id: str) -> None:
        """Switch to an existing conversation and restore its context."""

        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise ValueError(
                "conversation_id must be a non-empty string"
            )

        if self.db_path is None:
            raise RuntimeError(
                "SQLite persistence is required for conversation management"
            )

        with self._connect() as connection:
            result = connection.execute(
                """
                SELECT conversation_id
                FROM conversations
                WHERE conversation_id = ?
                """,
                (conversation_id,),
            ).fetchone()

        if result is None:
            raise ValueError(
                f"Conversation not found: {conversation_id}"
            )

        self.conversation_id = conversation_id
        self.history.clear()
        self.current_topic = None

        self._load_conversation()

    def list_conversations(self) -> list[dict]:
        """Return all conversations with their metadata."""

        if self.db_path is None:
            raise RuntimeError(
                "SQLite persistence is required for conversation management"
            )

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    c.conversation_id,
                    c.current_topic,
                    c.created_at,
                    c.updated_at,
                    COUNT(t.id) AS turn_count
                FROM conversations c
                LEFT JOIN conversation_turns t
                    ON c.conversation_id = t.conversation_id
                GROUP BY c.conversation_id
                ORDER BY c.updated_at DESC, c.conversation_id
                """
            ).fetchall()

        return [
            {
                "conversation_id": row[0],
                "current_topic": row[1],
                "created_at": row[2],
                "updated_at": row[3],
                "turn_count": row[4],
            }
            for row in rows
        ]

    def get_conversation_history(
        self,
        conversation_id: str | None = None,
        limit: int | None = None,
    ) -> list[ConversationTurn]:
        """Retrieve persisted history for a conversation."""

        target_id = (
            conversation_id
            if conversation_id is not None
            else self.conversation_id
        )

        if not isinstance(target_id, str) or not target_id.strip():
            raise ValueError(
                "conversation_id must be a non-empty string"
            )

        if limit is not None and (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or limit < 1
        ):
            raise ValueError("limit must be a positive integer")

        if self.db_path is None:
            if target_id != self.conversation_id:
                raise RuntimeError(
                    "SQLite persistence is required to retrieve other conversations"
                )

            history = list(self.history)

            return history[-limit:] if limit is not None else history

        query = """
            SELECT query, answer, topic
            FROM conversation_turns
            WHERE conversation_id = ?
            ORDER BY id DESC
        """

        if limit is not None:
            query += " LIMIT ?"
            parameters = (target_id, limit)
        else:
            parameters = (target_id,)

        with self._connect() as connection:
            conversation = connection.execute(
                """
                SELECT conversation_id
                FROM conversations
                WHERE conversation_id = ?
                """,
                (target_id,),
            ).fetchone()

            if conversation is None:
                raise KeyError(
                    f"Conversation not found: {target_id}"
                )

            rows = connection.execute(
                query,
                parameters,
            ).fetchall()

        return [
            ConversationTurn(
                query=row[0],
                answer=row[1],
                topic=row[2],
            )
            for row in reversed(rows)
        ]

    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete one conversation and its persisted turns."""

        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise ValueError(
                "conversation_id must be a non-empty string"
            )

        if self.db_path is None:
            raise RuntimeError(
                "SQLite persistence is required for conversation management"
            )

        with self._connect() as connection:
            cursor = connection.execute(
                """
                DELETE FROM conversations
                WHERE conversation_id = ?
                """,
                (conversation_id,),
            )

            deleted = cursor.rowcount > 0

        if not deleted:
            return False

        if conversation_id == self.conversation_id:
            self.create_conversation()

        return True


    def clear(self) -> None:
        """Clear conversation history and topic."""

        self.history.clear()
        self.current_topic = None

        if self.db_path is not None:
            with self._connect() as connection:
                connection.execute(
                    """
                    DELETE FROM conversation_turns
                    WHERE conversation_id = ?
                    """,
                    (self.conversation_id,),
                )

                connection.execute(
                    """
                    UPDATE conversations
                    SET current_topic = NULL,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE conversation_id = ?
                    """,
                    (self.conversation_id,),
                )
