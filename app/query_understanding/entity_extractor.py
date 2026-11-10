import re


class EntityExtractor:

    STOP_WORDS = {
        "what", "why", "when", "where", "who", "which",
        "how", "is", "are", "am", "was", "were", "the", "a",
        "an", "of", "in", "on", "at", "to", "for",
        "and", "or", "with", "from", "by", "about",
        "explain", "describe", "define", "tell", "me",
        "give", "show", "can", "could", "would",
        "please", "my", "your", "do", "does"
    }

    DATE_PATTERN = re.compile(
        r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b"
    )

    TIME_PATTERN = re.compile(
        r"\b(?:[01]?\d|2[0-3]):[0-5]\d(?:\s?[ap]m)?\b",
        re.IGNORECASE
    )

    QUOTED_PATTERN = re.compile(
        r"""["']([^"']+)["']"""
    )

    TOKEN_PATTERN = re.compile(
        r"\b[a-zA-Z0-9]+\b"
    )

    def extract(self, query: str) -> dict:

        if not isinstance(query, str):
            raise TypeError("Query must be a string")

        dates = self.DATE_PATTERN.findall(query)

        times = self.TIME_PATTERN.findall(query)

        quoted_terms = self.QUOTED_PATTERN.findall(query)

        tokens = self.TOKEN_PATTERN.findall(query.lower())

        keywords = [
            token
            for token in tokens
            if token not in self.STOP_WORDS
            and len(token) > 1
        ]

        # Preserve order and remove duplicates.
        keywords = list(dict.fromkeys(keywords))

        return {
            "dates": dates,
            "times": times,
            "quoted_terms": quoted_terms,
            "keywords": keywords
        }