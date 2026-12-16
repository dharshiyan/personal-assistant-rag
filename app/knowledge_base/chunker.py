
import re

from app.knowledge_base.models import TextChunk


class TextChunker:
    """Split document text while preserving section and paragraph context."""

    _HEADING_STOPWORDS = {
        "a", "an", "and", "as", "at", "by", "for", "from",
        "in", "into", "of", "on", "or", "the", "to", "with",
    }

    _MARKDOWN_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")
    _NUMBERED_HEADING = re.compile(
        r"^\s*(?:\d+(?:\.\d+)*[.)]?|[IVXLCDM]+[.)])\s+(.+?)\s*$",
        re.IGNORECASE,
    )

    def __init__(
        self,
        chunk_size: int = 500,
        overlap: int = 80,
    ):
        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
            raise TypeError("Chunk size must be an integer")

        if not isinstance(overlap, int) or isinstance(overlap, bool):
            raise TypeError("Overlap must be an integer")

        if chunk_size <= 0:
            raise ValueError("Chunk size must be greater than zero")

        if overlap < 0:
            raise ValueError("Overlap cannot be negative")

        if overlap >= chunk_size:
            raise ValueError("Overlap must be smaller than chunk size")

        self.chunk_size = chunk_size
        self.overlap = overlap

    @classmethod
    def _is_heading(cls, line: str) -> bool:
        """Identify likely standalone section headings."""

        line = line.strip()

        if not line or len(line) > 120:
            return False

        if cls._MARKDOWN_HEADING.match(line):
            return True

        numbered_match = cls._NUMBERED_HEADING.match(line)
        if numbered_match:
            return True

        # Headings should be short and should not look like sentences.
        if len(line.split()) > 10:
            return False

        if re.search(r"[.!?;:]$", line):
            return False

        words = re.findall(r"[A-Za-z0-9]+", line)

        if not words:
            return False

        # Recognize ALL-CAPS headings.
        if line.isupper() and any(char.isalpha() for char in line):
            return True

        # Recognize title-case headings while allowing lowercase
        # connecting words such as "of", "and", and "the".
        for word in words:
            if (
                word.lower() not in cls._HEADING_STOPWORDS
                and not word.isupper()
                and not word[0].isupper()
            ):
                return False

        return True

    @classmethod
    def _extract_sections(cls, text: str) -> list[list[str]]:
        """
        Convert text into sections.

        Each section contains its heading, if present, followed by
        its paragraphs.
        """

        sections = []
        current_section = []
        current_paragraph = []

        def flush_paragraph():
            if current_paragraph:
                paragraph = " ".join(current_paragraph).strip()

                if paragraph:
                    current_section.append(paragraph)

                current_paragraph.clear()

        def flush_section():
            flush_paragraph()

            if current_section:
                sections.append(current_section.copy())
                current_section.clear()

        for line in text.splitlines():
            stripped = line.strip()

            if not stripped:
                flush_paragraph()
                continue

            if cls._is_heading(stripped):
                flush_section()

                # Keep the heading inside its own section.
                current_section.append(stripped)
                continue

            current_paragraph.append(stripped)

        flush_section()

        return sections

    def _split_section(
        self,
        section: list[str],
        global_start: int,
    ) -> list[TextChunk]:
        """Split one section, preferring paragraph boundaries."""

        paragraphs = [
            re.findall(r"\S+", paragraph)
            for paragraph in section
        ]

        paragraphs = [words for words in paragraphs if words]

        if not paragraphs:
            return []

        words = []
        paragraph_ends = set()

        for paragraph in paragraphs:
            words.extend(paragraph)
            paragraph_ends.add(len(words))

        chunks = []
        step = self.chunk_size - self.overlap
        start = 0
        total_words = len(words)

        while start < total_words:
            target_end = min(
                start + self.chunk_size,
                total_words,
            )

            end = target_end

            if target_end < total_words:
                # Prefer the last paragraph boundary within the
                # chunk-size limit, provided it advances the chunk.
                valid_boundaries = [
                    boundary
                    for boundary in paragraph_ends
                    if start < boundary <= target_end
                ]

                if valid_boundaries:
                    end = max(valid_boundaries)

            # Safety: always make forward progress.
            if end <= start:
                end = target_end

            chunk_text = " ".join(words[start:end])

            chunks.append(
                TextChunk(
                    text=chunk_text,
                    start_word=global_start + start,
                    end_word=global_start + end,
                )
            )

            if end == total_words:
                break

            # Preserve the existing overlap behavior.
            start = max(start + 1, end - self.overlap)

        return chunks

    def split(self, text: str) -> list[TextChunk]:
        """Split text into heading-aware, paragraph-preserving chunks."""

        if not isinstance(text, str):
            raise TypeError("Input must be a string")

        text = text.strip()

        if not text:
            return []

        sections = self._extract_sections(text)

        chunks = []
        global_word_position = 0

        for section in sections:
            section_word_count = sum(
                len(re.findall(r"\S+", paragraph))
                for paragraph in section
            )

            section_chunks = self._split_section(
                section,
                global_word_position,
            )

            chunks.extend(section_chunks)
            global_word_position += section_word_count

        return chunks
