
import json
import tempfile
import unittest

from pathlib import Path

import fitz
from docx import Document as DocxDocument

from app.knowledge_base.document_loader import DocumentLoader
from app.knowledge_base.text_cleaner import clean_document_text
from app.knowledge_base.chunker import TextChunker
from app.knowledge_base.ingestion import DocumentIngestionPipeline


class TestDocumentIngestion(unittest.TestCase):

    def setUp(self):

        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    # -----------------------------------------
    # 1. Document cleaning tests
    # -----------------------------------------

    def test_document_cleaning(self):

        text = "  Hello   WORLD  \n\n\n  Machine Learning  "

        result = clean_document_text(text)

        self.assertEqual(
            result,
            "Hello WORLD\n\nMachine Learning"
        )

    def test_document_cleaning_preserves_case(self):

        result = clean_document_text(
            "Artificial Intelligence"
        )

        self.assertEqual(
            result,
            "Artificial Intelligence"
        )

    def test_invalid_cleaning_input(self):

        with self.assertRaises(TypeError):
            clean_document_text(None)

    # -----------------------------------------
    # 2. Document chunking tests
    # -----------------------------------------

    def test_chunking(self):

        text = " ".join(
            f"word{i}" for i in range(12)
        )

        chunker = TextChunker(
            chunk_size=5,
            overlap=2
        )

        chunks = chunker.split(text)

        self.assertEqual(len(chunks), 4)

        self.assertEqual(
            len(chunks[0].text.split()),
            5
        )

    def test_chunk_overlap(self):

        text = "one two three four five six seven eight"

        chunker = TextChunker(
            chunk_size=5,
            overlap=2
        )

        chunks = chunker.split(text)

        first_words = chunks[0].text.split()
        second_words = chunks[1].text.split()

        self.assertEqual(
            first_words[-2:],
            second_words[:2]
        )

    def test_empty_chunking(self):

        chunker = TextChunker()

        self.assertEqual(
            chunker.split("   "),
            []
        )

    def test_invalid_chunk_configuration(self):

        with self.assertRaises(ValueError):
            TextChunker(chunk_size=5, overlap=5)

    # -----------------------------------------
    # 3. Document loader tests
    # -----------------------------------------

    def test_txt_loading(self):

        file_path = self.root / "sample.txt"

        file_path.write_text(
            "Hello from a text document.",
            encoding="utf-8"
        )

        loader = DocumentLoader()

        document = loader.load(file_path)

        self.assertEqual(
            document.file_type,
            "txt"
        )

        self.assertEqual(
            document.pages[0].text,
            "Hello from a text document."
        )

        self.assertEqual(
            document.pages[0].page_number,
            1
        )

    def test_pdf_loading(self):

        file_path = self.root / "sample.pdf"

        pdf = fitz.open()

        page = pdf.new_page()

        page.insert_text(
            (72, 72),
            "Hello from a PDF document."
        )

        pdf.save(str(file_path))
        pdf.close()

        document = DocumentLoader().load(file_path)

        self.assertEqual(
            document.file_type,
            "pdf"
        )

        self.assertIn(
            "Hello from a PDF document.",
            document.pages[0].text
        )

    def test_docx_loading(self):

        file_path = self.root / "sample.docx"

        doc = DocxDocument()

        doc.add_paragraph(
            "Hello from a Word document."
        )

        doc.save(str(file_path))

        document = DocumentLoader().load(file_path)

        self.assertEqual(
            document.file_type,
            "docx"
        )

        self.assertIn(
            "Hello from a Word document.",
            document.pages[0].text
        )

    def test_missing_document(self):

        file_path = self.root / "missing.txt"

        with self.assertRaises(FileNotFoundError):
            DocumentLoader().load(file_path)

    def test_unsupported_document(self):

        file_path = self.root / "sample.csv"

        file_path.write_text(
            "name,value",
            encoding="utf-8"
        )

        with self.assertRaises(ValueError):
            DocumentLoader().load(file_path)

    # -----------------------------------------
    # 4. Complete ingestion pipeline tests
    # -----------------------------------------

    def test_process_file(self):

        file_path = self.root / "knowledge.txt"

        file_path.write_text(
            "Artificial Intelligence is an important field. "
            "Machine Learning is a subset of Artificial Intelligence. "
            "Deep Learning uses neural networks. "
            "Natural Language Processing works with text data.",
            encoding="utf-8"
        )

        pipeline = DocumentIngestionPipeline(
            chunk_size=10,
            overlap=2
        )

        chunks = pipeline.process_file(file_path)

        self.assertGreater(len(chunks), 0)

        for chunk in chunks:

            self.assertTrue(chunk.chunk_id)
            self.assertTrue(chunk.doc_id)
            self.assertTrue(chunk.text)

            self.assertEqual(
                chunk.metadata["filename"],
                "knowledge.txt"
            )

            self.assertEqual(
                chunk.metadata["file_type"],
                "txt"
            )

            self.assertGreater(
                chunk.metadata["word_count"],
                0
            )

    def test_ingestion_and_jsonl_storage(self):

        documents_dir = self.root / "documents"
        output_file = self.root / "processed" / "chunks.jsonl"

        documents_dir.mkdir()

        (documents_dir / "first.txt").write_text(
            "Artificial Intelligence and Machine Learning.",
            encoding="utf-8"
        )

        (documents_dir / "second.txt").write_text(
            "Natural Language Processing and Information Retrieval.",
            encoding="utf-8"
        )

        pipeline = DocumentIngestionPipeline(
            chunk_size=10,
            overlap=2
        )

        report = pipeline.ingest_directory(
            documents_dir,
            output_file
        )

        self.assertEqual(
            report["total_files_found"],
            2
        )

        self.assertEqual(
            len(report["processed_files"]),
            2
        )

        self.assertEqual(
            len(report["failed_files"]),
            0
        )

        self.assertGreater(
            report["total_chunks"],
            0
        )

        self.assertTrue(output_file.exists())

        with output_file.open(
            "r",
            encoding="utf-8"
        ) as file:

            records = [
                json.loads(line)
                for line in file
                if line.strip()
            ]

        self.assertEqual(
            len(records),
            report["total_chunks"]
        )

        self.assertIn("chunk_id", records[0])
        self.assertIn("doc_id", records[0])
        self.assertIn("text", records[0])
        self.assertIn("metadata", records[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
