import re
import unicodedata


def normalize_text(text: str) -> str:

    if not isinstance(text, str):
        raise TypeError("Input must be a string")

    # Unicode normalization
    text = unicodedata.normalize("NFKC", text)

    # Convert to lowercase
    text = text.lower()

    # Remove unnecessary whitespace
    text = re.sub(r"\s+", " ", text)

    # Remove leading and trailing spaces
    text = text.strip()

    return text