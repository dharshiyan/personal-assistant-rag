
import re


class ReferenceResolver:
    """Resolves follow-up references using the previous conversation topic."""

    def resolve(self, query: str, topic: str | None = None) -> str:
        """
        Rewrite a follow-up query using the current conversation topic.

        Args:
            query: User's original query.
            topic: Previously identified conversation topic.

        Returns:
            Context-aware rewritten query, or original query if
            no suitable reference is found.
        """
        if not isinstance(query, str):
            raise TypeError("Query must be a string")

        if topic is not None and not isinstance(topic, str):
            raise TypeError("Topic must be a string or None")

        original_query = query.strip()

        if not original_query or not topic or not topic.strip():
            return original_query

        topic = topic.strip()
        punctuation = ""

        # Preserve final punctuation.
        if original_query.endswith(("?", "!", ".")):
            punctuation = original_query[-1]
            query_text = original_query[:-1].strip()
        else:
            query_text = original_query

        # Case-insensitive matching while preserving the user's text.
        lower_query = query_text.lower()

        # Pattern 1: "What are its applications?"
        possessive_patterns = [
            (
                r"^(what are|what were|what were the)\s+its\s+(.+)$",
                r"\1 the \2 of " + topic,
            ),
            (
                r"^(what is|what was)\s+its\s+(.+)$",
                r"\1 the \2 of " + topic,
            ),
            (
                r"^(explain|describe|list|name)\s+its\s+(.+)$",
                r"\1 the \2 of " + topic,
            ),
            (
                r"^(give me|tell me)\s+its\s+(.+)$",
                r"\1 the \2 of " + topic,
            ),
        ]

        for pattern, replacement in possessive_patterns:
            if re.match(pattern, lower_query, flags=re.IGNORECASE):
                resolved = re.sub(
                    pattern,
                    replacement,
                    lower_query,
                    count=1,
                    flags=re.IGNORECASE,
                )
                return resolved + punctuation

        # Pattern 2: "Explain it", "Tell me about it".
        simple_patterns = [
            (
                r"^(explain|describe|define)\s+it$",
                r"\1 " + topic,
            ),
            (
                r"^(tell me about|what about)\s+it$",
                r"\1 " + topic,
            ),
            (
                r"^(give examples of|examples of|applications of)\s+it$",
                r"\1 " + topic,
            ),
        ]

        for pattern, replacement in simple_patterns:
            if re.match(pattern, lower_query, flags=re.IGNORECASE):
                resolved = re.sub(
                    pattern,
                    replacement,
                    lower_query,
                    count=1,
                    flags=re.IGNORECASE,
                )
                return resolved + punctuation

        # Pattern 3: Replace references at the end of a query.
        reference_patterns = [
            (r"\bof (it|this|that)\b", f"of {topic}"),
            (r"\babout (it|this|that)\b", f"about {topic}"),
            (r"\bfor (it|this|that)\b", f"for {topic}"),
            (r"\bof (them|these|those)\b", f"of {topic}"),
        ]

        for pattern, replacement in reference_patterns:
            if re.search(pattern, lower_query):
                resolved = re.sub(
                    pattern,
                    replacement,
                    lower_query,
                    count=1,
                )
                return resolved + punctuation

        # Pattern 4: "What is this?" / "What is that?"
        demonstrative_patterns = [
            (r"^(what is|explain|describe) (this|that)$",
             r"\1 " + topic),
        ]

        for pattern, replacement in demonstrative_patterns:
            if re.match(pattern, lower_query):
                resolved = re.sub(
                    pattern,
                    replacement,
                    lower_query,
                    count=1,
                )
                return resolved + punctuation

        # No supported reference found.
        return original_query
