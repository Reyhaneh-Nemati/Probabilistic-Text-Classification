"""Tokenizer and vocabulary for the statistical analysis."""

from collections.abc import Iterable
import re

from sms_spam.data import normalize

TOKEN = re.compile(r"[^\W_]+")


def tokenize(text: str) -> list[str]:
    """Extract runs of Unicode letters and digits, splitting at punctuation."""
    return TOKEN.findall(normalize(text))


def fit_vocabulary(documents: Iterable[list[str]]) -> dict[str, int]:
    words = set()
    for document in documents:
        words.update(document)
    return {word: index for index, word in enumerate(sorted(words))}
