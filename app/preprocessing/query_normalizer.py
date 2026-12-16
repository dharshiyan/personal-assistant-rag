
import re
import unicodedata


# Keep the acronym alongside its expanded meaning.
# This allows retrieval to match documents containing either form.
ABBREVIATIONS = {
    "AI": "artificial intelligence",
    "ML": "machine learning",
    "DL": "deep learning",
    "NLP": "natural language processing",
    "ANN": "artificial neural network",
    "CNN": "convolutional neural network",
    "RNN": "recurrent neural network",
    "SVM": "support vector machine",
    "KNN": "k nearest neighbors",
    "RL": "reinforcement learning",
    "LLM": "large language model",
    "RAG": "retrieval augmented generation",
    "EDA": "exploratory data analysis",
}

# Match complete abbreviations only, never substrings inside words.
_ABBREVIATION_PATTERN = re.compile(
    r"\b(" + "|".join(
        re.escape(key)
        for key in sorted(ABBREVIATIONS, key=len, reverse=True)
    ) + r")\b",
    flags=re.IGNORECASE,
)


def normalize_query(query: str) -> str:
    """
    Normalize a query and expand recognized abbreviations.

    The original acronym is retained alongside its expansion.

    Examples:
        "What is AI?" -> "what is ai artificial intelligence?"
        "Explain ML" -> "explain ml machine learning"
    """
    if not isinstance(query, str):
        raise TypeError("Query must be a string")

    query = unicodedata.normalize("NFKC", query)
    query = query.casefold()
    query = re.sub(r"\s+", " ", query).strip()

    if not query:
        return ""

    def replace_abbreviation(match: re.Match) -> str:
        abbreviation = match.group(0)
        expansion = ABBREVIATIONS[abbreviation.upper()]

        return f"{abbreviation} {expansion}"

    query = _ABBREVIATION_PATTERN.sub(
        replace_abbreviation,
        query,
    )

    return query
