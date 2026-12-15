"""Tokenizer and vocabulary for the statistical analysis."""

from collections.abc import Iterable
import re

import numpy as np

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


def count_matrix(documents, vocabulary):
    """Build a message-by-word matrix of raw token counts."""
    matrix = np.zeros((len(documents), len(vocabulary)))
    for row, document in enumerate(documents):
        for word in document:
            if word in vocabulary:
                matrix[row, vocabulary[word]] += 1
    return matrix
