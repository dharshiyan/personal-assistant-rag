from __future__ import annotations

import re

from app.memory.personal_memory import PersonalMemory


class PersonalInfoHandler:
    """
    Rule-based personal fact capture and retrieval.

    Only explicitly phrased, supported facts are stored. This handler does not
    infer personal attributes from unrelated conversation text.
    """

    FIELD_LABELS = {
        "name": "name",
        "college": "college",
        "degree": "degree or course",
        "department": "department",
        "skills": "skills",
        "interests": "interests",
        "location": "location",
    }

    QUESTION_PATTERNS = {
        "name": (
            r"\bname\b",
            r"\bwho am i\b",
            r"\bwhat am i called\b",
        ),
        "college": (
            r"\bcollege\b",
            r"\buniversity\b",
            r"\binstitute\b",
            r"\bwhere do i study\b",
            r"\bwhere am i studying\b",
            r"\bwhich college do i attend\b",
            r"\bwhere do i attend\b",
        ),
        "degree": (
            r"\bdegree\b",
            r"\bcourse\b",
            r"\bwhat am i studying\b",
            r"\bwhat do i study\b",
        ),
        "department": (
            r"\bdepartment\b",
            r"\bmajor\b",
            r"\bbranch\b",
        ),
        "skills": (
            r"\bskills?\b",
            r"\bprogramming languages?\b",
            r"\btechnologies\b",
            r"\bwhat languages do i know\b",
            r"\bwhat do i know\b",
            r"\bwhat can i do\b",
        ),
        "interests": (
            r"\binterests?\b",
            r"\bhobbies\b",
            r"\bwhat do i like doing\b",
            r"\bwhat am i interested in\b",
        ),
        "location": (
            r"\bwhere do i live\b",
            r"\bmy location\b",
            r"\bmy city\b",
        ),
    }

    # Deliberately narrow capture patterns: no generic "my X is Y" extraction.
    CAPTURE_PATTERNS = (
        (
            "name",
            re.compile(
                (
                    r"^\s*(?:(?:please\s+)?(?:update|change|set)\s+)?"
                    r"my name(?:\s+(?:is|to))?\s+(.+?)\s*[.!?]*$"
                ),
                re.I,
            ),
        ),
        ("college", re.compile(
            r"^\s*my (?:college|university|institute) is\s+(.+?)\s*[.!?]*$", re.I
        )),
        ("college", re.compile(
            r"^\s*i study at\s+(.+?)\s*[.!?]*$", re.I
        )),
        ("degree", re.compile(
            r"^\s*my (?:degree|course) is\s+(.+?)\s*[.!?]*$", re.I
        )),
        ("department", re.compile(
            r"^\s*my (?:department|major|branch) is\s+(.+?)\s*[.!?]*$", re.I
        )),
        ("skills", re.compile(
            r"^\s*i know\s+(.+?)\s*[.!?]*$", re.I
        )),
        ("interests", re.compile(
            r"^\s*(?:my interests are|i am interested in|i'm interested in)\s+"
            r"(.+?)\s*[.!?]*$", re.I
        )),
        ("location", re.compile(
            r"^\s*my (?:city|location) is\s+(.+?)\s*[.!?]*$", re.I
        )),
    )

    def __init__(self, memory: PersonalMemory | None = None):
        self.memory = memory if memory is not None else PersonalMemory()

    @staticmethod
    def _clean_value(value: str) -> str:
        return " ".join(value.strip(" \t\r\n.,!?;:").split())

    def _capture_fact(self, query: str) -> tuple[str, str] | None:
        for field, pattern in self.CAPTURE_PATTERNS:
            match = pattern.fullmatch(query)
            if match:
                value = self._clean_value(match.group(1))
                if value:
                    return field, value
        return None

    def _requested_field(self, query: str) -> str | None:
        normalized = query.lower()
        for field, patterns in self.QUESTION_PATTERNS.items():
            if any(re.search(pattern, normalized) for pattern in patterns):
                return field
        return None

    def _is_retrieve_all(self, query: str) -> bool:
        patterns = (
            r"\b(show|list|display|get|retrieve)\s+"
            r"(all|everything)\s+(my\s+)?"
            r"(personal\s+)?(details|information|data|facts|profile)\b",
            r"\bwho\s+am\s+i\b",
            r"\b(all|everything)\s+about\s+me\b",
            r"\bwhat do you know about me\b",
            r"\bwhat do you remember about me\b",
            r"\btell me everything about myself\b",
            r"\btell me about myself\b",
            r"\bmy personal information\b",
            r"\bmy saved details\b",
            r"\bmy saved information\b",
            r"\bmy profile\b",
            r"\bshow my details\b",
            r"\blist my details\b",
        )

        return any(re.search(pattern, query, re.I) for pattern in patterns)

    def _profile_response(self) -> str:
        facts = self.memory.list_facts()

        if not facts:
            return "You don't have any saved personal details yet."

        lines = ["Your saved personal details:"]

        for key, value in facts.items():
            label = self.FIELD_LABELS.get(
                key,
                key.replace("_", " ").capitalize()
            )
            lines.append(f"- {label.capitalize()}: {value}")

        return "\n".join(lines)

    def process(self, query: str) -> dict:
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if not query.strip():
            raise ValueError("query cannot be empty")

        captured = self._capture_fact(query)
        if captured:
            field, value = captured
            self.memory.set_fact(field, value)
            label = self.FIELD_LABELS[field]

            is_update = bool(
                re.match(
                    r"^\s*(?:please\s+)?(?:update|change|set)\b",
                    query,
                    re.I,
                )
            )

            answer = (
                f"I've updated your {label} to {value}."
                if is_update
                else f"I've saved that your {label} is {value}."
            )

            return {
                "status": "success",
                "operation": "stored",
                "field": field,
                "answer": answer,
                "has_answer": True,
            }

        normalized = query.strip().lower()
        if self._is_retrieve_all(normalized):
            return {
                "status": "success",
                "operation": "retrieve_all",
                "field": None,
                "answer": self._profile_response(),
                "has_answer": bool(self.memory.list_facts()),
            }

        field = self._requested_field(normalized)
        if field is None:
            return {
                "status": "unsupported",
                "operation": "none",
                "field": None,
                "answer": (
                    "I couldn't identify which personal detail you want. "
                    "Try asking about your name, college, degree, department, "
                    "skills, interests, or location."
                ),
                "has_answer": False,
            }

        value = self.memory.get_fact(field)
        if value is None:
            label = self.FIELD_LABELS[field]
            return {
                "status": "not_found",
                "operation": "retrieve_specific",
                "field": field,
                "answer": f"I don't have your {label} stored yet. You can tell me explicitly.",
                "has_answer": False,
            }

        label = self.FIELD_LABELS[field]
        return {
            "status": "success",
            "operation": "retrieve_specific",
            "field": field,
            "answer": f"Your {label} is {value}.",
            "has_answer": True,
        }