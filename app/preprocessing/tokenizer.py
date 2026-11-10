import re


def tokenize(text: str) -> list:

    if not isinstance(text, str):
        raise TypeError("Input must be a string")

    # Extract words and numbers
    tokens = re.findall(r"\b[\w']+\b", text)

    return tokens