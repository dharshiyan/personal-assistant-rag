# Personal Assistant – Local RAG System

A Python-based personal assistant that combines local Retrieval-Augmented Generation (RAG), personal information management, conversation context, and task management.

The system is designed to retrieve relevant information from local documents, maintain conversation history, answer questions using extractive techniques, and manage personal tasks through SQLite.

## Features

### 1. Document Processing
- Load documents from local sources.
- Extract and clean document content.
- Split documents into manageable text chunks.
- Prepare documents for indexing and retrieval.

### 2. Hybrid Information Retrieval
- TF-IDF-based retrieval.
- BM25-based retrieval.
- Reciprocal Rank Fusion (RRF).
- Relevance ranking and context selection.
- Duplicate removal and weak-result filtering.

### 3. Answer Generation
- Extractive answer generation.
- Context-based responses.
- Answer confidence estimation.
- Source identification.

### 4. Conversation Management
- SQLite-based conversation persistence.
- Conversation history management.
- Topic extraction.
- Follow-up question handling.
- Reference resolution.

### 5. Personal Memory
- Store and retrieve personal information.
- SQLite-based local memory storage.
- Handle personal-information queries.

### 6. Task Management
- Add tasks.
- List stored tasks.
- Mark tasks as completed.
- Delete tasks.
- SQLite-based task persistence.

**Note:** Reminder requests are currently stored as tasks. OS-level notifications are not implemented.

## Technology Stack

- Python
- SQLite
- TF-IDF
- BM25
- Reciprocal Rank Fusion
- NLP and text processing
- `uv` for Python environment management
- `unittest` for automated testing

## Project Architecture

The project follows a modular architecture with separate components for document processing, retrieval, answer generation, conversation management, personal memory, and task management.

## Project Setup

### Prerequisites

- Python 3.14 or compatible Python version
- Git
- uv (recommended)

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/personal-assistant-rag.git
cd personal-assistant-rag
```

Replace `YOUR_GITHUB_USERNAME` with your GitHub username.

### 2. Create a virtual environment

```bash
uv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
uv pip install -r requirements.txt
```

### 5. Run automated tests

```bash
python -m unittest discover -s tests -v
```

## Local Data and Privacy

This project uses local documents and SQLite databases.

The following data is intentionally excluded from the GitHub repository:

- Original documents in `data/documents/`
- Personal memory databases
- Task databases
- Conversation databases
- Generated indexes
- Processed document chunks
- Python virtual environments
- Local backup folders

Users must provide their own documents and local data when setting up the application.

## Testing

The project has completed multiple development and integration testing stages.

Latest reported test result:

**195 tests passed.**

## Development Roadmap

- [x] Document preprocessing and chunking
- [x] Intent detection and query routing
- [x] Document ingestion
- [x] Hybrid retrieval
- [x] Context ranking and selection
- [x] Extractive answer generation
- [x] Conversation context and reference resolution
- [x] Personal memory management
- [x] Task management
- [ ] FastAPI backend
- [ ] Web user interface
- [ ] Full system integration and final validation

## Project Status

Core local RAG, conversation management, personal memory, and task management components have been implemented and tested.

Further development is planned for the API backend and web interface.

## License

MIT License (to be added when the repository license is finalized).