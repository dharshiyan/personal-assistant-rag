"""Natural-language interface for safe local task operations."""
import re
from app.actions.task_store import TaskStore


class ActionHandler:
    _ADD = (
        re.compile(r"^\s*(?:please\s+)?(?:add|create|save)\s+(?:a\s+)?task(?:\s+to)?\s+(.+?)\s*$", re.I),
        re.compile(r"^\s*remind\s+me\s+to\s+(.+?)\s*$", re.I),
        re.compile(r"^\s*remember\s+to\s+(.+?)\s*$", re.I),
    )
    _LIST = re.compile(
        r"\b(?:list|show|view|display)\b.*\b(?:my\s+)?(?:tasks?|to[\s-]?dos?)\b|\bmy\s+tasks?\b",
        re.I,
    )
    _COMPLETE = re.compile(
        r"^\s*(?:please\s+)?(?:complete|finish|done|mark\s+as\s+complete)\s+(?:task\s+)?(?:#?(\d+)|(.+?))\s*$",
        re.I,
    )
    _DELETE = re.compile(
        r"^\s*(?:please\s+)?(?:delete|remove)\s+(?:task\s+)?(?:#?(\d+)|(.+?))\s*$",
        re.I,
    )

    def __init__(self, store=None):
        self.store = store if store is not None else TaskStore()

    @staticmethod
    def _result(status, operation, answer, has_answer=True, task=None, tasks=None):
        return {
            "status": status,
            "operation": operation,
            "answer": answer,
            "has_answer": has_answer,
            "task": task,
            "tasks": tasks,
        }

    def process(self, query):
        if not isinstance(query, str):
            raise TypeError("Query must be a string")
        query = query.strip()
        if not query:
            return self._result("invalid", "none", "Please enter an action.", False)

        for pattern in self._ADD:
            match = pattern.match(query)
            if match:
                title = match.group(1).strip().strip(" .!?\\\"'")
                if not title:
                    return self._result("invalid", "create", "Please provide a task description.", False)
                task = self.store.add_task(title)
                return self._result("success", "created", f"Task #{task['id']} added: {task['title']}", task=task)

        if self._LIST.search(query):
            tasks = self.store.list_tasks()
            if not tasks:
                answer = "You have no tasks yet."
            else:
                answer = "Your tasks:\\n" + "\\n".join(
                    f"#{task['id']} [{task['status']}] {task['title']}" for task in tasks
                )
            return self._result("success", "listed", answer, tasks=tasks)

        match = self._COMPLETE.match(query)
        if match:
            identifier = match.group(1) or match.group(2).strip()
            task = self.store.complete_task(identifier)
            if task is None:
                return self._result("not_found", "complete", f"I couldn't find task {identifier}.", False)
            return self._result("success", "completed", f"Completed task #{task['id']}: {task['title']}", task=task)

        match = self._DELETE.match(query)
        if match:
            identifier = match.group(1) or match.group(2).strip()
            task = self.store.delete_task(identifier)
            if task is None:
                return self._result("not_found", "delete", f"I couldn't find task {identifier}.", False)
            return self._result("success", "deleted", f"Deleted task #{task['id']}: {task['title']}", task=task)

        return self._result(
            "unsupported",
            "none",
            "I can add, list, complete, or delete tasks. Try 'add task to revise Unit 1' or 'list my tasks'.",
            False,
        )
