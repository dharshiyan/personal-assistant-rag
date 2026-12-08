
"""Initialise the PersonalAssistant project for a fresh or existing installation."""

import os
from pathlib import Path

from app.main import PersonalAssistantPipeline
from app.knowledge_base.document_loader import DocumentLoader
from app.knowledge_base.ingestion import DocumentIngestionPipeline
from app.retrieval.index_builder import HybridIndexBuilder


def main() -> int:
    project_root = Path(__file__).resolve().parent
    os.chdir(project_root)

    data_dir = project_root / "data"
    documents_dir = data_dir / "documents"
    processed_dir = data_dir / "processed"
    indexes_dir = data_dir / "indexes"

    chunks_path = processed_dir / "chunks.jsonl"
    index_path = indexes_dir / "hybrid_index.joblib"

    print("\nPersonalAssistant - Project Setup")
    print("=" * 45)

    # 1. Create required directories.
    for directory in (
        data_dir,
        documents_dir,
        processed_dir,
        indexes_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    print("[OK] Local data directories ready.")

    # 2. Initialise existing SQLite databases.
    # Existing records are preserved by CREATE TABLE IF NOT EXISTS.
    PersonalAssistantPipeline(
        index_path=index_path,
        conversation_db_path=data_dir / "conversations.db",
        conversation_id="default",
        personal_memory_db_path=data_dir / "personal_memory.db",
    )

    # ActionHandler -> TaskStore initialises data/tasks.db.
    print("[OK] Conversation database initialised.")
    print("[OK] Personal memory database initialised.")
    print("[OK] Task database initialised.")

    # 3. Detect supported documents.
    supported_extensions = DocumentLoader.SUPPORTED_EXTENSIONS

    document_files = sorted(
        path
        for path in documents_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in supported_extensions
    )

    if not document_files:
        print("\n[INFO] No supported documents found.")
        print("[INFO] Add documents to data/documents/ later.")
        print("[INFO] RAG indexing skipped.")

        if index_path.exists():
            print("[INFO] Existing RAG index preserved.")

        return 0

    # 4. Process documents using the existing ingestion modules.
    print(f"\n[INFO] Found {len(document_files)} supported document(s).")

    ingestion = DocumentIngestionPipeline(
        chunk_size=500,
        overlap=80,
    )

    all_chunks = []
    failed_files = []

    for document in document_files:
        try:
            chunks = ingestion.process_file(document)
            all_chunks.extend(chunks)
            print(f"[OK] Processed: {document.name}")

        except Exception as error:
            failed_files.append((document.name, str(error)))
            print(f"[WARNING] Failed: {document.name} - {error}")

    if not all_chunks:
        print("\n[WARNING] No valid text chunks were generated.")
        print("[INFO] Existing processed data and index were preserved.")
        return 0

    # Save only after successful document processing.
    ingestion.save_chunks(all_chunks, chunks_path)

    print(f"\n[OK] Generated {len(all_chunks)} document chunks.")

    # 5. Build the hybrid retrieval index.
    print("\n[INFO] Building the hybrid retrieval index...")

    try:
        report = HybridIndexBuilder().build_index(
            chunks_path=chunks_path,
            index_path=index_path,
        )
    except Exception as error:
        print(f"[ERROR] Index building failed: {error}")
        return 1

    print("[OK] Hybrid index built successfully.")
    print(f"     Indexed chunks: {report['total_chunks_indexed']}")
    print(f"     TF-IDF features: {report['tfidf_features']}")
    print(f"     Index location: {report['index_path']}")

    if failed_files:
        print(f"\n[WARNING] {len(failed_files)} document(s) could not be processed.")

    print("\nSetup completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
