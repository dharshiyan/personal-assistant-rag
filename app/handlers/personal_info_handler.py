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
        "name": (r"\bname\b", r"\bwho am i\b"),
        "college": (
            r"\bcollege\b", r"\buniversity\b", r"\binstitute\b",
            r"\bwhere do i study\b", r"\bwhere am i studying\b",
        ),
        "degree": (r"\bdegree\b", r"\bcourse\b", r"\bwhat am i studying\b"),
        "department": (r"\bdepartment\b", r"\bmajor\b", r"\bbranch\b"),
        "skills": (
            r"\bskills?\b", r"\bprogramming languages?\b",
            r"\bwhat languages do i know\b", r"\bwhat do i know\b",
        ),
        "interests": (r"\binterests?\b", r"\bhobbies\b"),
        "location": (r"\bwhere do i live\b", r"\bmy location\b"),
    }

    # Deliberately narrow capture patterns: no generic "my X is Y" extraction.
    CAPTURE_PATTERNS = (
        ("name", re.compile(r"^\s*my name is\s+(.+?)\s*[.!?]*$", re.I)),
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

    def _profile_response(self) -> str:
        facts = self.memory.list_facts()
        if not facts:
            return (
                "I don't have any personal information stored yet. "
                "You can tell me facts explicitly, for example: "
                "'My name is Alex' or 'My college is ABC Institute'."
            )

        lines = ["Here is the personal information you have shared with me:"]
        for key, value in facts.items():
            label = self.FIELD_LABELS.get(key, key.replace("_", " "))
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
            return {
                "status": "success",
                "operation": "stored",
                "field": field,
                "answer": f"I've saved that your {label} is {value}.",
                "has_answer": True,
            }

        normalized = query.strip().lower()
        if (
            re.search(r"\b(who am i|tell me about myself|what do you know about me|"
                      r"my personal information|my profile)\b", normalized)
        ):
            return {
                "status": "success",
                "operation": "profile",
                "field": None,
                "answer": self._profile_response(),
                "has_answer": True,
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
                "operation": "retrieve",
                "field": field,
                "answer": f"I don't have your {label} stored yet. You can tell me explicitly.",
                "has_answer": False,
            }

        label = self.FIELD_LABELS[field]
        return {
            "status": "success",
            "operation": "retrieved",
            "field": field,
            "answer": f"Your {label} is {value}.",
            "has_answer": True,
        }
