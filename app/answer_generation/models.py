from dataclasses import dataclass
from typing import Any


@dataclass
class SentenceCandidate:
    text: str
    score: float
    query_coverage: float
    chunk_id: str
    metadata: dict[str, Any]


@dataclass
class AnswerResult:
    query: str
    answer: str
    sentences: list[str]
    has_answer: bool


@dataclass
class SourceAttribution:
    chunk_id: str
    filename: str
    metadata: dict[str, Any]


@dataclass
class ConfidenceResult:
    confidence_score: float
    is_confident: bool
    reason: str