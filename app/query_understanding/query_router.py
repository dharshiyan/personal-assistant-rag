from dataclasses import dataclass

from app.query_understanding.intent_detector import IntentDetector
from app.query_understanding.entity_extractor import EntityExtractor


@dataclass(frozen=True)
class QueryAnalysis:

    original_query: str
    intent: str
    route: str
    confidence: float
    entities: dict
    matched_rule: str


class QueryRouter:

    ROUTE_MAP = {

        "GREETING": "RULE_BASED",

        "SMALL_TALK": "RULE_BASED",

        "PERSONAL_INFO": "PERSONAL_RAG",

        "TIME_QUERY": "SYSTEM_UTILITY",

        "ACTION": "ACTION_HANDLER",

        "KNOWLEDGE": "GENERAL_RAG",

        "UNKNOWN": "FALLBACK"
    }

    def __init__(self):

        self.intent_detector = IntentDetector()

        self.entity_extractor = EntityExtractor()

    def analyze(self, original_query: str, cleaned_query: str) -> QueryAnalysis:

        if not isinstance(original_query, str):
            raise TypeError("Original query must be a string")

        if not isinstance(cleaned_query, str):
            raise TypeError("Cleaned query must be a string")

        intent_result = self.intent_detector.detect(cleaned_query)

        entities = self.entity_extractor.extract(cleaned_query)

        route = self.ROUTE_MAP[intent_result.intent]

        return QueryAnalysis(
            original_query=original_query,
            intent=intent_result.intent,
            route=route,
            confidence=intent_result.confidence,
            entities=entities,
            matched_rule=intent_result.matched_rule
        )