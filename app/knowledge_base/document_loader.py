
import hashlib
from pathlib import Path

import pymupdf
from docx import Document as DocxDocument

from app.knowledge_base.models import (
    ExtractedPage,
    LoadedDocument
)


class DocumentLoader:

    SUPPORTED_EXTENSIONS = {
        ".txt",
        ".pdf",
        ".docx"
    }

    def load(self, file_path: str | Path) -> LoadedDocument:

        path = Path(file_path).expanduser().resolve()

        if not path.exists():
            raise FileNotFoundError(
                f"Document not found: {path}"
            )

        if not path.is_file():
            raise ValueError(
                f"Path is not a file: {path}"
            )

        extension = path.suffix.lower()

        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported document format: {extension}"
            )

        raw_content = path.read_bytes()

        if not raw_content:
            raise ValueError("Document is empty")

        content_hash = hashlib.sha256(
            raw_content
        ).hexdigest()

        if extension == ".txt":
            pages = self._load_txt(raw_content)

        elif extension == ".pdf":
            pages = self._load_pdf(path)

        else:
            pages = self._load_docx(path)

        return LoadedDocument(
            source_path=str(path),
            filename=path.name,
            file_type=extension.lstrip("."),
            content_hash=content_hash,
            pages=tuple(pages)
        )

    def _load_txt(self, raw_content: bytes) -> list:

        try:
            text = raw_content.decode("utf-8-sig")

        except UnicodeDecodeError as error:
            raise ValueError(
                "TXT file must use UTF-8 encoding"
            ) from error

        return [
            ExtractedPage(
                page_number=1,
                text=text
            )
        ]

    def _load_pdf(self, path: Path) -> list:

        pages = []

        try:
            with pymupdf.open(str(path)) as pdf:

                if pdf.is_encrypted:
                    raise ValueError(
                        f"Encrypted PDF is not supported: {path.name}"
                    )

                for page_number, page in enumerate(pdf, start=1):

                    text = page.get_text("text")

                    pages.append(
                        ExtractedPage(
                            page_number=page_number,
                            text=text
                        )
                    )

        except ValueError:
            raise

        except Exception as error:
            raise RuntimeError(
                f"Failed to extract PDF: {path.name}"
            ) from error

        return pages

    def _load_docx(self, path: Path) -> list:

        try:
            document = DocxDocument(str(path))

            content = []

            # Extract paragraphs
            for paragraph in document.paragraphs:

                if paragraph.text.strip():
                    content.append(paragraph.text)

            # Extract tables
            for table in document.tables:

                for row in table.rows:

                    cells = [
                        cell.text.strip()
                        for cell in row.cells
                    ]

                    content.append(" | ".join(cells))

            text = "\n".join(content)

            return [
                ExtractedPage(
                    page_number=1,
                    text=text
                )
            ]

        except Exception as error:
            raise RuntimeError(
                f"Failed to extract DOCX: {path.name}"
            ) from error
