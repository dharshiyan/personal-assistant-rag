import re
import unicodedata


def tokenize_text(text: str) -> list[str]:
    if not isinstance(text, str):
        raise TypeError("Input must be a string")

    text = unicodedata.normalize("NFKC", text).lower()

    return re.findall(r"\b[a-z0-9]+\b", text)