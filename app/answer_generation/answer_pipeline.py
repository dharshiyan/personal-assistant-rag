from dataclasses import dataclass

from app.retrieval.context_selector import ContextSelection

from app.answer_generation.models import (
    AnswerResult,
    ConfidenceResult,
    SentenceCandidate,
    SourceAttribution,
)

from app.answer_generation.sentence_ranker import SentenceRanker
from app.answer_generation.answer_generator import AnswerGenerator
from app.answer_generation.source_attributor import SourceAttributor
from app.answer_generation.confidence_evaluator import ConfidenceEvaluator


@dataclass
class AnswerPipelineResult:
    answer_result: AnswerResult
    confidence_result: ConfidenceResult
    sources: list[SourceAttribution]
    candidates: list[SentenceCandidate]


class AnswerPipeline:

    def __init__(
        self,
        sentence_ranker=None,
        answer_generator=None,
        source_attributor=None,
        confidence_evaluator=None,
        top_k: int = 5,
    ):
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer")

        self.sentence_ranker = sentence_ranker or SentenceRanker()
        self.answer_generator = answer_generator or AnswerGenerator()
        self.source_attributor = source_attributor or SourceAttributor()
        self.confidence_evaluator = (
            confidence_evaluator or ConfidenceEvaluator()
        )

        self.top_k = top_k

    def generate(
        self,
        query: str,
        context_selection: ContextSelection,
    ) -> AnswerPipelineResult:

        if not isinstance(query, str):
            raise TypeError("query must be a string")

        if not query.strip():
            raise ValueError("query cannot be empty")

        if not isinstance(context_selection, ContextSelection):
            raise TypeError(
                "context_selection must be a ContextSelection"
            )

        # Step 1: Rank relevant sentences.
        candidates = self.sentence_ranker.rank(
            query,
            context_selection,
            top_k=self.top_k,
        )

        # Step 2: Generate an extractive answer.
        answer_result = self.answer_generator.generate(
            query,
            candidates,
        )

        # Step 3: Evaluate answer confidence.
        confidence_result = self.confidence_evaluator.evaluate(
            answer_result,
            candidates,
        )

        # Step 4: Apply fallback if confidence is insufficient.
        final_answer = self.confidence_evaluator.apply_fallback(
            answer_result,
            confidence_result,
        )

        # Step 5: Attribute sources to the final answer.
        sources = self.source_attributor.attribute(
            final_answer,
            candidates,
        )

        return AnswerPipelineResult(
            answer_result=final_answer,
            confidence_result=confidence_result,
            sources=sources,
            candidates=candidates,
        )