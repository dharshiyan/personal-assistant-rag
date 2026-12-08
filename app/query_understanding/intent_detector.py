import re
from dataclasses import dataclass


@dataclass(frozen=True)
class IntentResult:
    intent: str
    confidence: float
    matched_rule: str


class IntentDetector:

    def __init__(self):

        self.rules = {

            "GREETING": [
                r"^(hi|hello|hey|good morning|good afternoon|good evening)[!. ]*$",
                r"^(hi|hello|hey)\s+there[!. ]*$"
            ],

            "SMALL_TALK": [
                r"^how are you[?.! ]*$",
                r"^how is it going[?.! ]*$",
                r"^what's up[?.! ]*$",
                r"^how are things[?.! ]*$",
                r"\bok\b",
                r"\bokay\b",
                r"\bthanks\b",
                r"\bthank you\b",
                r"\bgood\b",
            ],

            "PERSONAL_INFO": [
                r"\bwho am i\b",
                r"\bwhat do you know about me\b",
                r"\btell me about myself\b",
                r"\bmy personal information\b",
                r"\bmy profile\b",
                # Personal profile questions
                r"\bwho am i\b",
                r"\bwhat do you know about me\b",
                r"\btell me about myself\b",
                r"\bmy personal information\b",
                r"\bmy profile\b",

                # Personal fact questions
                r"\bwhat is my\b",
                r"\bwhat's my\b",
                r"\bwhich .+ do i\b",
                r"\bwhat .+ do i know\b",
                r"\bwhere do i study\b",
                r"\bwhere am i studying\b",
                r"\bwhat are my\b",

                # Explicit personal fact statements
                r"^my .+ is .+",
                r"^my .+ are .+",
                r"^i study at\b",
                r"^i am studying\b",
                r"^i know\b",
                r"^remember that my\b",
                r"\bwho am i\b",
                r"\bwhat do you know about me\b",
                r"\btell me about myself\b",
                r"\bmy personal information\b",
                r"\bmy profile\b",

                # Personal fact questions
                r"\bwhat is my\b",
                r"\bwhat's my\b",
                r"\bwhich .+ do i\b",
                r"\bwhat .+ do i know\b",
                r"\bwhere do i study\b",
                r"\bwhere am i studying\b",
                r"\bwhat are my\b",

                # Explicit supported fact statements
                r"^\s*my name is\b",
                r"^\s*my (college|university|institute) is\b",
                r"^\s*i study at\b",
                r"^\s*my (degree|course) is\b",
                r"^\s*my (department|major|branch) is\b",
                r"^\s*i know\b",
                r"^\s*(my interests are|i am interested in|i'm interested in)\b",
                r"^\s*my (city|location) is\b",

                r"^\s*(?:please\s+)?(?:update|change|set)\s+my name(?:\s+(?:is|to))?\s+\S",

               # Retrieve all personal information
                r"\bshow all my\b",
                r"\blist all my\b",
                r"\bdisplay all my\b",
                r"\bget all my\b",
                r"\bretrieve all my\b",
                r"\ball my personal details\b",
                r"\ball my saved information\b",
                r"\beverything about me\b",
                r"\bwhat do you remember about me\b",
                r"\bmy saved details\b",
                r"\bmy saved information\b",
                r"\bshow my details\b",
                r"\blist my details\b",

                # Flexible specific personal information questions
                r"\bshow my\b",
                r"\btell me my\b",
                r"\bget my\b",
                r"\bretrieve my\b",
                r"\bwhich .+ do i\b",
                r"\bwhat .+ do i have\b",
                r"\bwhat .+ do i know\b",
                r"\bwhat do i like\b",  
            ],

            "TIME_QUERY": [
                r"\bwhat time is it\b",
                r"\bwhat is the time\b",
                r"\bwhat is the current time\b",
                r"\bwhat's the time\b",
                r"\bwhat's the current time\b",
                r"\bthe time\b",
                r"\bthe current time\b",
                r"\bwhat date is it\b",
                r"\bwhat is the date\b",
                r"\bwhat is the current date\b",
                r"\bwhat's the date\b",
                r"\bwhat's the current date\b",
                r"\bthe date\b",
                r"\bthe current date\b",
                r"\bwhat is today's date\b",
                r"\bwhat is the date today\b",
                r"\bcurrent time\b",
                r"\bcurrent date\b",
                r"\bwhat is today's date\b",
                r"\bwhat is the date today\b",
                r"\bwhat is the current date\b",
                r"\btime\b",
                r"\bdate\b",
                r"\bday\b",
                r"\bweekday\b",
                r"\btoday\b",
            ],

            "ACTION": [
                r"^(open|create|delete|save|update|search|find|remind)\b",
                r"\b(add|create)\s+(a\s+)?task\b",
                r"\b(save|remember)\s+to\b",
                r"\bremind\s+me\s+to\b",
                r"\b(list|show|view|display)\b.*\b(tasks?|to[\s-]?dos?)\b",
                r"\bmy\s+tasks?\b",
                r"\b(complete|finish|delete|remove)\s+(task\s+)?(#?\d+|.+)",
                r"\b(show|list|view|get)\s+(my\s+)?tasks?\b",
                r"\b(add|create|remember)\s+(a\s+)?task\b",
                r"\b(complete|finish|delete|remove)\s+(my\s+)?task\b",
            ],

            "KNOWLEDGE": [
                r"^(what|who|why|when|where|which|how)\b",
                r"^(explain|define|describe|tell me about)\b",
                r"^(give me|show me|list|compare|differentiate)\b",
                r"\bwhat is\b",
                r"\bwho is\b",
                r"\bhow does\b",
                r"\bhow to\b",
                r"\bexplain\b",
                r"\bdefine\b",
                r"\btell me about\b",
                r"\b(machine learning|artificial intelligence|deep learning)\b",
            ]
        }

        # Compile rules once during initialization.
        self.compiled_rules = {
            intent: [
                re.compile(pattern, re.IGNORECASE)
                for pattern in patterns
            ]
            for intent, patterns in self.rules.items()
        }

        # Specific intents are checked before general knowledge.
        self.priority = [
            "GREETING",
            "SMALL_TALK",
            "PERSONAL_INFO",
            "TIME_QUERY",
            "ACTION",
            "KNOWLEDGE"
        ]

    def detect(self, query: str) -> IntentResult:

        if not isinstance(query, str):
            raise TypeError("Query must be a string")

        query = query.strip().lower()

        if not query:
            return IntentResult(
                intent="UNKNOWN",
                confidence=0.0,
                matched_rule="empty_query"
            )

        for intent in self.priority:

            for pattern in self.compiled_rules[intent]:

                if pattern.search(query):

                    return IntentResult(
                        intent=intent,
                        confidence=0.95,
                        matched_rule=pattern.pattern
                    )

        return IntentResult(
            intent="UNKNOWN",
            confidence=0.0,
            matched_rule="no_matching_rule"
        )