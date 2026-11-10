
from dataclasses import dataclass


@dataclass(frozen=True)
class ExtractedPage:
    page_number: int
    text: str


@dataclass(frozen=True)
class LoadedDocument:
    source_path: str
    filename: str
    file_type: str
    content_hash: str
    pages: tuple[ExtractedPage, ...]


@dataclass(frozen=True)
class TextChunk:
    text: str
    start_word: int
    end_word: int


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    doc_id: str
    text: str
    metadata: dict
