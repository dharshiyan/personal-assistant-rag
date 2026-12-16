from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from app.actions.task_store import TaskStore
from app.handlers.action_handler import ActionHandler

from app.main import PersonalAssistantPipeline

from threading import RLock

from app.handlers.action_handler import ActionHandler
from app.actions.task_store import TaskStore

import logging
from pathlib import Path
from threading import RLock
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from app.actions.task_store import TaskStore
from app.handlers.action_handler import ActionHandler
from app.main import PersonalAssistantPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)
# ---------------------------------------------------------------------------
# Paths and application setup
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"

DATA_DIR.mkdir(parents=True, exist_ok=True)

_conversation_lock = RLock()

assistant = PersonalAssistantPipeline(
    conversation_db_path=DATA_DIR / "conversations.db",
    conversation_id="default",
    personal_memory_db_path=DATA_DIR / "personal_memory.db",
    action_handler=ActionHandler(
        store=TaskStore(db_path=DATA_DIR / "tasks.db")
    ),
)

app = FastAPI(
    title="Personal Assistant API",
    description="Local RAG Personal Assistant Backend",
    version="1.1.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=5000)
    conversation_id: str | None = None

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Query cannot be empty.")
        return value

    @field_validator("conversation_id")
    @classmethod
    def validate_conversation_id(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()
            if not value:
                raise ValueError("Conversation ID cannot be empty.")
        return value


class MemoryRequest(BaseModel):
    fact_key: str = Field(min_length=1, max_length=100)
    fact_value: str = Field(min_length=1, max_length=2000)

    @field_validator("fact_key", "fact_value")
    @classmethod
    def strip_values(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Value cannot be empty.")
        return value


class TaskRequest(BaseModel):
    title: str = Field(min_length=1, max_length=500)

    @field_validator("title")
    @classmethod
    def strip_title(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Task title cannot be empty.")
        return value




# ---------------------------------------------------------------------------
# Core endpoints
# ---------------------------------------------------------------------------

@app.get("/")
def root():
    return {
        "message": "Personal Assistant API is running",
        "docs": "/docs",
        "ui": "/ui",
    }


@app.get("/health")
def health():
    return {"status": "healthy", "service": "Personal Assistant API"}


@app.get("/ui", include_in_schema=False)
def frontend():
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/chat")
def chat(request: ChatRequest) -> dict[str, Any]:
    try:
        with _conversation_lock:
            if request.conversation_id is not None:
                try:
                    assistant.conversation_context.switch_conversation(
                        request.conversation_id
                    )
                except (KeyError, ValueError):
                    raise HTTPException(
                        status_code=404,
                        detail="Conversation not found.",
                    ) from None

            return assistant.process_query(request.query)

    except FileNotFoundError as exc:
        logger.exception("Required resource unavailable during chat processing.")
        raise HTTPException(
            status_code=503,
            detail="A required local resource is unavailable.",
        ) from exc
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

# ---------------------------------------------------------------------------
# Personal memory endpoints
# ---------------------------------------------------------------------------

@app.get("/api/memory")
def get_memory():
    return {"facts": assistant.personal_info_handler.memory.list_facts()}


@app.post("/api/memory")
def save_memory(request: MemoryRequest):
    assistant.personal_info_handler.memory.set_fact(
        request.fact_key,
        request.fact_value,
    )
    return {"status": "success", "fact_key": request.fact_key}


@app.delete("/api/memory/{fact_key}")
def delete_memory(fact_key: str):
    deleted = assistant.personal_info_handler.memory.delete_fact(fact_key)
    if not deleted:
        raise HTTPException(status_code=404, detail="Memory fact not found.")
    return {"status": "success", "fact_key": fact_key}


@app.delete("/api/memory")
def clear_memory():
    assistant.personal_info_handler.memory.clear()
    return {"status": "success", "message": "Personal memory cleared."}


# ---------------------------------------------------------------------------
# Task endpoints
# ---------------------------------------------------------------------------

@app.get("/api/tasks")
def get_tasks(status: Literal["all", "pending", "completed"] = "all"):
    selected_status = None if status == "all" else status
    tasks = assistant.action_handler.store.list_tasks(selected_status)
    # Newest tasks first; keep task IDs so duplicates remain distinguishable.
    tasks = sorted(tasks, key=lambda task: int(task["id"]), reverse=True)
    return {"tasks": tasks}


@app.post("/api/tasks")
def create_task(request: TaskRequest):
    task = assistant.action_handler.store.add_task(request.title)
    return {"status": "success", "task": task}


@app.patch("/api/tasks/{task_id}/complete")
def complete_task(task_id: str):
    task = assistant.action_handler.store.complete_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found.")
    return {"status": "success", "task": task}


@app.delete("/api/tasks/{task_id}")
def delete_task(task_id: str):
    task = assistant.action_handler.store.delete_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found.")
    return {"status": "success", "task": task}


# ---------------------------------------------------------------------------
# Conversation endpoints
# ---------------------------------------------------------------------------

@app.get("/api/conversations")
def get_conversations():
    conversations = assistant.conversation_context.list_conversations()
    conversations = sorted(
        conversations,
        key=lambda item: item.get("updated_at") or item.get("created_at") or "",
        reverse=True,
    )
    return {"conversations": conversations}


@app.post("/api/conversations")
def create_conversation():
    with _conversation_lock:
        conversation_id = assistant.conversation_context.create_conversation()

    return {"status": "success", "conversation_id": conversation_id}

@app.get("/api/conversations/{conversation_id}")
def get_conversation(conversation_id: str):
    try:
        turns = assistant.conversation_context.get_conversation_history(
            conversation_id
        )
    except (KeyError, ValueError):
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        ) from None

    return {
        "conversation_id": conversation_id,
        "turns": [
            {"query": turn.query, "answer": turn.answer}
            for turn in turns
        ],
    }


@app.post("/api/conversations/{conversation_id}/activate")
def activate_conversation(conversation_id: str):
    with _conversation_lock:
        try:
            assistant.conversation_context.switch_conversation(conversation_id)
        except (KeyError, ValueError):
            raise HTTPException(
                status_code=404,
                detail="Conversation not found.",
            ) from None

    return {"status": "success", "conversation_id": conversation_id}


@app.delete("/api/conversations/{conversation_id}")
def delete_conversation(conversation_id: str):
    with _conversation_lock:
        deleted = assistant.conversation_context.delete_conversation(
            conversation_id
        )
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )
    return {"status": "success", "conversation_id": conversation_id}
