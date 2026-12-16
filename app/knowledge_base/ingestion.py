
import hashlib
import json
import os

from dataclasses import asdict
from pathlib import Path

from app.knowledge_base.document_loader import DocumentLoader
from app.knowledge_base.text_cleaner import clean_document_text
from app.knowledge_base.chunker import TextChunker
from app.knowledge_base.models import DocumentChunk

import logging

logger = logging.getLogger(__name__)


class DocumentIngestionPipeline:

    def __init__(
        self,
        chunk_size: int = 500,
        overlap: int = 80
    ):

        self.loader = DocumentLoader()

        self.chunker = TextChunker(
            chunk_size=chunk_size,
            overlap=overlap
        )

    def process_file(
        self,
        file_path: str | Path
    ) -> list[DocumentChunk]:

        document = self.loader.load(file_path)

        document_chunks = []

        doc_id = document.content_hash

        for page in document.pages:

            cleaned_text = clean_document_text(
                page.text
            )

            if not cleaned_text:
                continue

            chunks = self.chunker.split(
                cleaned_text
            )

            for chunk_index, chunk in enumerate(chunks):

                chunk_hash_input = (
                    f"{doc_id}:"
                    f"{page.page_number}:"
                    f"{chunk_index}:"
                    f"{chunk.text}"
                )

                chunk_id = hashlib.sha256(
                    chunk_hash_input.encode("utf-8")
                ).hexdigest()

                metadata = {
                    "filename": document.filename,
                    "source_path": document.source_path,
                    "file_type": document.file_type,
                    "page_number": page.page_number,
                    "chunk_index": chunk_index,
                    "word_count": len(chunk.text.split()),
                    "char_count": len(chunk.text),
                    "start_word": chunk.start_word,
                    "end_word": chunk.end_word
                }

                document_chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        text=chunk.text,
                        metadata=metadata
                    )
                )

        return document_chunks

    def ingest_directory(
        self,
        input_directory: str | Path,
        output_path: str | Path
    ) -> dict:

        input_directory = Path(
            input_directory
        ).expanduser().resolve()

        output_path = Path(
            output_path
        ).expanduser().resolve()

        if not input_directory.exists():
            raise FileNotFoundError(
                f"Directory not found: {input_directory}"
            )

        if not input_directory.is_dir():
            raise ValueError(
                "Input path must be a directory"
            )

        supported_extensions = (
            self.loader.SUPPORTED_EXTENSIONS
        )

        files = sorted(
            path
            for path in input_directory.rglob("*")
            if path.is_file()
            and path.suffix.lower() in supported_extensions
        )

        all_chunks = []
        processed_files = []
        failed_files = []

        for file_path in files:

            try:
                chunks = self.process_file(file_path)

                all_chunks.extend(chunks)

                processed_files.append(
                    file_path.name
                )

            except Exception as error:

                logger.exception(
                    "Failed to process document: %s",
                    file_path.name,
                )

                failed_files.append({
                    "filename": file_path.name,
                    "error": str(error)
                })

        self.save_chunks(
            all_chunks,
            output_path
        )

        return {
            "total_files_found": len(files),
            "processed_files": processed_files,
            "failed_files": failed_files,
            "total_chunks": len(all_chunks),
            "output_path": str(output_path)
        }

    @staticmethod
    def save_chunks(
        chunks: list[DocumentChunk],
        output_path: str | Path
    ) -> None:

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temporary_path = output_path.with_suffix(
            output_path.suffix + ".tmp"
        )

        try:

            with temporary_path.open(
                "w",
                encoding="utf-8"
            ) as file:

                for chunk in chunks:

                    record = asdict(chunk)

                    file.write(
                        json.dumps(
                            record,
                            ensure_ascii=False
                        ) + "\n"
                    )

            # Replace the previous output only after
            # the new JSONL file has been written.
            os.replace(
                temporary_path,
                output_path
            )

        finally:

            if temporary_path.exists():
                temporary_path.unlink()


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[2]

    documents_directory = (
        project_root / "data" / "documents"
    )

    output_file = (
        project_root / "data" / "processed" / "chunks.jsonl"
    )

    pipeline = DocumentIngestionPipeline(
        chunk_size=500,
        overlap=80
    )

    result = pipeline.ingest_directory(
        documents_directory,
        output_file
    )

    print("\nDocument Ingestion Report")
    print("-" * 40)

    for key, value in result.items():
        print(f"{key}: {value}")
