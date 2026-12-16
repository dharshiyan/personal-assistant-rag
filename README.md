# Personal Assistant — Local RAG System

A Python-based, local-first AI personal assistant that combines **Retrieval-Augmented Generation (RAG), personal memory, conversation management, and task management** through a FastAPI backend and web interface.

The application retrieves relevant information from user-provided local documents, maintains persistent conversation history, answers questions using extractive techniques, remembers personal information, and manages tasks using SQLite.

The core answering pipeline does not require a pretrained LLM or an external AI API.

## Features

### 1. Document Processing
- Load documents from local sources.
- Support TXT, PDF, and DOCX document formats.
- Extract and clean document content.
- Split documents into manageable text chunks.
- Preserve document metadata and source information.
- Prepare processed documents for indexing and retrieval.

### 2. Hybrid Information Retrieval
- TF-IDF-based retrieval.
- BM25-based retrieval.
- Reciprocal Rank Fusion (RRF).
- Relevance ranking and context selection.
- Duplicate removal and weak-result filtering.
- Source-aware retrieval results.

### 3. Answer Generation
- Extractive answer generation.
- Context-based responses.
- Answer confidence estimation.
- Source identification.
- Fallback responses when relevant information is unavailable.

### 4. Conversation Management
- SQLite-based conversation persistence.
- Multiple conversation support.
- Conversation history management.
- Topic extraction.
- Follow-up question handling.
- Reference resolution.
- Conversation-specific context isolation.

### 5. Personal Memory
- Store and retrieve personal information.
- SQLite-based local memory storage.
- Handle personal-information queries.
- View, search, add, and delete saved information through the API and web interface.

### 6. Task Management
- Add tasks.
- List stored tasks.
- Mark tasks as completed.
- Delete tasks.
- SQLite-based task persistence.

**Note:** Reminder requests are currently stored as tasks. OS-level notifications are not implemented.

### 7. Web Application and API
- FastAPI backend.
- Web-based chat interface.
- Conversation management through the UI.
- Personal memory management interface.
- Task management interface.
- Light and dark interface support.
- API validation and error handling.

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Backend | FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Database | SQLite |
| Retrieval | TF-IDF, BM25 |
| Ranking | Reciprocal Rank Fusion |
| NLP | Text processing and query normalization |
| Index Storage | Joblib |
| Environment | uv, Python virtual environments |
| Testing | unittest |

## Project Architecture

The application follows a modular architecture that separates document processing, retrieval, answer generation, memory, conversation handling, and task management.

### Main Components

| Module | Responsibility |
|---|---|
| `app/knowledge_base/` | Document loading, processing, ingestion, and chunking |
| `app/retrieval/` | TF-IDF, BM25, and hybrid retrieval |
| `app/answer_generation/` | Extractive answer generation |
| `app/retrieval/context_selector.py` | Context selection and ranking |
| `app/conversation/` | Conversation persistence and context management |
| `app/memory/` | Personal memory storage and retrieval |
| `app/actions/` | Task storage and task operations |
| `app/handlers/` | Personal information and action handling |
| `app/` | Main assistant pipeline and FastAPI application |
| `static/` | Web interface assets |
| `tests/` | Automated unit and integration tests |
| `scripts/` | Development and evaluation utilities |
| `data/` | Local documents, databases, indexes, and processed data |

### Request Processing Flow

1. The user submits a query through the web interface or API.
2. The assistant validates and normalizes the query.
3. The query router identifies the appropriate processing route.
4. The relevant component handles the request:
   - Rule-based processing
   - General document retrieval
   - Personal memory retrieval
   - Task and action handling
   - System utilities
5. For document questions, hybrid retrieval selects relevant chunks.
6. Context selection prepares information for extractive answer generation.
7. The assistant returns the response.
8. Successful responses are persisted in conversation history.

## Project Setup

### Prerequisites

- Windows, Linux, or macOS
- Python 3.14 (tested development environment)
- Git
- uv (recommended) or pip

### 1. Clone the repository

```bash
git clone https://github.com/dharshiyan/personal-assistant-rag.git
cd personal-assistant-rag
```

### 2. Create a virtual environment

Using uv:

```powershell
uv venv
```

Alternatively, using Python:

```powershell
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

Using uv:

```powershell
uv pip install -r requirements.txt
```

Alternatively:

```powershell
python -m pip install -r requirements.txt
```

### 5. Prepare local data

Create the required local data directories if they do not already exist:

```powershell
New-Item -ItemType Directory -Force data/documents, data/indexes
```

Add your own supported documents to `data/documents/`.

The application uses local document indexes and SQLite databases. Existing generated indexes and databases are not included in the repository.

**Important:** Build or generate the retrieval index using the project's document ingestion and indexing workflow before using document-based retrieval. Only load index artifacts generated by trusted project code.

### 6. Build the Retrieval Index

After placing supported documents (`.txt`, `.pdf`, or `.docx`) in `data/documents/`, run the document ingestion workflow to generate `data/processed/chunks.jsonl`.

Then build the hybrid retrieval index from the project root:

```powershell
python -m app.retrieval.index_builder
```

The generated index is saved to:

```text
data/indexes/hybrid_index.joblib
```

The index builder reports the number of indexed chunks and TF-IDF features. The generated index and processed data are local application artifacts and should not be committed to GitHub.

### 7. Start the application

Run the FastAPI application:

```powershell
python -m uvicorn app.api:app --reload
```

Open the application in your browser:

- Web interface: http://127.0.0.1:8000/ui
- API root: http://127.0.0.1:8000/
- Health check: http://127.0.0.1:8000/health
- API documentation: http://127.0.0.1:8000/docs

Stop the server using `Ctrl + C`.

## API Overview

The FastAPI backend provides endpoints for the following operations:

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Application information |
| `/health` | GET | Application health check |
| `/ui` | GET | Web interface |
| `/chat` | POST | Submit an assistant query |
| `/api/conversations` | GET | List conversations |
| `/api/conversations` | POST | Create a conversation |
| `/api/conversations/{id}` | GET | Retrieve conversation details |
| `/api/conversations/{id}/activate` | POST | Activate a conversation |
| `/api/conversations/{id}` | DELETE | Delete a conversation |
| `/api/memory` | GET | Retrieve saved personal information |
| `/api/memory` | POST | Save personal information |
| `/api/tasks` | GET | List tasks |
| `/api/tasks` | POST | Create a task |

Additional memory and task endpoints support deleting saved facts, completing tasks, and deleting tasks.

Interactive API documentation is available at `/docs` when the server is running.

## Automated Testing

The project uses Python's built-in `unittest` framework.

Run the complete test suite:

```powershell
python -m unittest discover -s tests -v
```

Run API tests separately:

```powershell
python -m unittest tests.test_api -v
```

### Testing Coverage

- Document processing and ingestion
- Text preprocessing and chunking
- Query routing
- Hybrid retrieval
- Context selection
- Extractive answer generation
- Conversation persistence
- Follow-up question handling
- Personal memory operations
- Task management
- FastAPI endpoints
- End-to-end integration
- Conversation isolation

**Latest development checkpoint:** 334 automated tests passed.

The test count may change as additional features and tests are introduced.

## Retrieval Evaluation and Performance

The current local retrieval implementation was evaluated using a manually labelled set of 12 queries.

| Metric | Result |
|---|---:|
| Precision@5 | 0.3000 |
| Recall@5 | 1.0000 |
| Mean Reciprocal Rank | 0.9583 |
| Retrieval Success Rate | 100% |

A local benchmark of 120 retrieval queries produced:

| Performance Metric | Result |
|---|---:|
| Average retrieval time | 0.55 ms |
| Median retrieval time | 0.46 ms |
| 95th percentile | 1.00 ms |
| Maximum retrieval time | 1.58 ms |
| Index loading time | 1,262.18 ms |

These measurements represent the current small local dataset and development environment, not a large-scale production benchmark.

Run the evaluation utilities:

```powershell
python scripts/evaluate_retrieval.py
python scripts/benchmark_retrieval.py
```

## Local Data and Privacy

This project is designed around local data storage.

The following data is intentionally excluded from the GitHub repository:

- Original documents in `data/documents/`
- Personal memory databases
- Task databases
- Conversation databases
- Generated retrieval indexes
- Processed document chunks
- Python virtual environments
- Local backup folders

Users must provide their own documents and local data when setting up the application.

Personal memory, tasks, and conversations are stored locally using SQLite.

**Security considerations:**
- Do not commit personal databases or private documents.
- Only load trusted generated index artifacts.
- The application is designed for local use; network deployment requires additional security controls such as authentication and appropriate access restrictions.

## Development Status

- [x] Document preprocessing and chunking
- [x] Intent detection and query routing
- [x] Document ingestion
- [x] Hybrid retrieval
- [x] Context ranking and selection
- [x] Extractive answer generation
- [x] Conversation context and reference resolution
- [x] Persistent conversation management
- [x] Personal memory management
- [x] Task management
- [x] FastAPI backend
- [x] Web user interface
- [x] End-to-end system integration
- [x] Error handling and logging review
- [x] Security audit
- [x] Retrieval quality evaluation
- [x] Performance benchmarking
- [x] Documentation and release preparation

## Project Status

The project has completed its core development, API and web integration, and initial production-readiness evaluation.

The current implementation provides a local-first personal assistant with hybrid document retrieval, persistent personal memory, conversation management, and task operations.

Further improvements can focus on retrieval quality at larger dataset sizes, additional capabilities, and deployment hardening.

## License

MIT License — to be added when the repository license is finalized.