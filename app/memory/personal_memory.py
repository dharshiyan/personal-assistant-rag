from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator


class PersonalMemory:
    """Small SQLite-backed store for explicitly supplied personal facts."""

    def __init__(self, db_path: str | Path = "data/personal_memory.db"):
        if not isinstance(db_path, (str, Path)):
            raise TypeError("db_path must be a string or Path")

        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_database()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path, timeout=10)
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA busy_timeout = 10000")
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize_database(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS personal_facts (
                    fact_key TEXT PRIMARY KEY,
                    fact_value TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    @staticmethod
    def _validate_key(fact_key: str) -> str:
        if not isinstance(fact_key, str):
            raise TypeError("fact_key must be a string")
        key = " ".join(fact_key.strip().lower().split())
        if not key:
            raise ValueError("fact_key cannot be empty")
        return key

    @staticmethod
    def _validate_value(fact_value: str) -> str:
        if not isinstance(fact_value, str):
            raise TypeError("fact_value must be a string")
        value = " ".join(fact_value.strip().split())
        if not value:
            raise ValueError("fact_value cannot be empty")
        return value

    def set_fact(self, fact_key: str, fact_value: str) -> None:
        """Insert a fact or replace its value while preserving its creation date."""
        key = self._validate_key(fact_key)
        value = self._validate_value(fact_value)

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO personal_facts (fact_key, fact_value)
                VALUES (?, ?)
                ON CONFLICT(fact_key) DO UPDATE SET
                    fact_value = excluded.fact_value,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (key, value),
            )

    def get_fact(self, fact_key: str) -> str | None:
        key = self._validate_key(fact_key)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT fact_value FROM personal_facts WHERE fact_key = ?",
                (key,),
            ).fetchone()
        return row[0] if row else None

    def list_facts(self) -> dict[str, str]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT fact_key, fact_value FROM personal_facts ORDER BY fact_key"
            ).fetchall()
        return dict(rows)

    def delete_fact(self, fact_key: str) -> bool:
        key = self._validate_key(fact_key)
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM personal_facts WHERE fact_key = ?", (key,)
            )
        return cursor.rowcount > 0

    def clear(self) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM personal_facts")
