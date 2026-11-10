
import re

from app.knowledge_base.models import TextChunk


class TextChunker:

    def __init__(
        self,
        chunk_size: int = 500,
        overlap: int = 80
    ):

        if chunk_size <= 0:
            raise ValueError(
                "Chunk size must be greater than zero"
            )

        if overlap < 0:
            raise ValueError(
                "Overlap cannot be negative"
            )

        if overlap >= chunk_size:
            raise ValueError(
                "Overlap must be smaller than chunk size"
            )

        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, text: str) -> list[TextChunk]:

        if not isinstance(text, str):
            raise TypeError("Input must be a string")

        words = re.findall(r"\S+", text)

        if not words:
            return []

        chunks = []

        step = self.chunk_size - self.overlap

        for start in range(0, len(words), step):

            end = min(
                start + self.chunk_size,
                len(words)
            )

            chunk_text = " ".join(
                words[start:end]
            )

            chunks.append(
                TextChunk(
                    text=chunk_text,
                    start_word=start,
                    end_word=end
                )
            )

            if end == len(words):
                break

        return chunks
