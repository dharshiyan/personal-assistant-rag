"""SQLite persistence for local tasks."""
from __future__ import annotations
import sqlite3
from pathlib import Path
from contextlib import contextmanager

class TaskStore:
    def __init__(self, db_path: str | Path = "data/tasks.db"):
        if db_path is None:
            raise ValueError("db_path cannot be None")
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connect(self):
        con = sqlite3.connect(
            self.db_path,
            timeout=10
        )

        con.row_factory = sqlite3.Row
        con.execute("PRAGMA busy_timeout = 10000")

        try:
            yield con
            con.commit()

        except Exception:
            con.rollback()
            raise

        finally:
            con.close()

    def _initialize(self):
        with self._connect() as con:
            con.execute("""CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK(status IN ('pending', 'completed')),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )""")

    @staticmethod
    def _validate_title(title):
        if not isinstance(title, str):
            raise TypeError("Task title must be a string")
        title = title.strip()
        if not title:
            raise ValueError("Task title cannot be empty")
        if len(title) > 500:
            raise ValueError("Task title cannot exceed 500 characters")
        return title

    @staticmethod
    def _dict(row):
        return dict(row) if row is not None else None

    def add_task(self, title):
        title = self._validate_title(title)
        with self._connect() as con:
            cur = con.execute("INSERT INTO tasks(title) VALUES (?)", (title,))
            return self._dict(con.execute("SELECT * FROM tasks WHERE id=?", (cur.lastrowid,)).fetchone())

    def list_tasks(self, status=None):
        if status not in (None, "pending", "completed"):
            raise ValueError("Invalid task status")
        with self._connect() as con:
            if status is None:
                rows = con.execute("SELECT * FROM tasks ORDER BY id DESC").fetchall()
            else:
                rows = con.execute("SELECT * FROM tasks WHERE status=? ORDER BY id DESC", (status,)).fetchall()
            return [self._dict(row) for row in rows]

    def _find(self, con, identifier):
        if isinstance(identifier, int) or (isinstance(identifier, str) and identifier.isdigit()):
            return con.execute("SELECT * FROM tasks WHERE id=?", (int(identifier),)).fetchone()
        return con.execute("SELECT * FROM tasks WHERE lower(title)=lower(?) ORDER BY id DESC LIMIT 1", (str(identifier).strip(),)).fetchone()

    def complete_task(self, identifier):
        with self._connect() as con:
            row = self._find(con, identifier)
            if row is None:
                return None
            con.execute("UPDATE tasks SET status='completed', updated_at=CURRENT_TIMESTAMP WHERE id=?", (row["id"],))
            return self._dict(con.execute("SELECT * FROM tasks WHERE id=?", (row["id"],)).fetchone())

    def delete_task(self, identifier):
        with self._connect() as con:
            row = self._find(con, identifier)
            if row is None:
                return None
            task = self._dict(row)
            con.execute("DELETE FROM tasks WHERE id=?", (row["id"],))
            return task

    def clear(self):
        with self._connect() as con:
            con.execute("DELETE FROM tasks")
            con.execute("DELETE FROM sqlite_sequence WHERE name='tasks'")
