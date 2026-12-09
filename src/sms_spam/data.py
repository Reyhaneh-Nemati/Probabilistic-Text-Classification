"""Read, audit, deduplicate, and split labeled messages."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import unicodedata

import numpy as np


@dataclass(frozen=True)
class Message:
    id: int
    label: int
    text: str


def normalize(text: str) -> str:
    """Normalize Unicode, case, and whitespace for grouping and analysis."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def read_messages(path: Path) -> list[Message]:
    messages = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            label, separator, text = line.partition("\t")
            cleaned = normalize(text)
            if label not in {"ham", "spam"} or not separator or not cleaned:
                raise ValueError(f"Invalid dataset row {line_number}")
            messages.append(Message(line_number, int(label == "spam"), cleaned))
    return messages


def deduplicate(messages: list[Message]) -> tuple[list[Message], dict[str, int]]:
    groups = defaultdict(list)
    for message in messages:
        groups[message.text].append(message)

    kept = []
    duplicates = conflicts = conflict_groups = 0
    for group in groups.values():
        if len({message.label for message in group}) > 1:
            conflicts += len(group)
            conflict_groups += 1
        else:
            kept.append(group[0])
            duplicates += len(group) - 1
    return kept, {
        "duplicate_rows_removed": duplicates,
        "conflicting_rows_removed": conflicts,
        "conflicting_groups": conflict_groups,
    }


def stratified_split(messages: list[Message], seed: int) -> dict[str, list[Message]]:
    """Allocate approximately 70%, 15%, 15% within each class."""
    rng = np.random.default_rng(seed)
    partitions = {"train": [], "validation": [], "test": []}
    for label in (0, 1):
        group = [message for message in messages if message.label == label]
        indices = rng.permutation(len(group))
        train_end = round(0.70 * len(group))
        validation_end = round(0.85 * len(group))
        for name, block in zip(
            partitions, (indices[:train_end], indices[train_end:validation_end], indices[validation_end:])
        ):
            partitions[name].extend(group[index] for index in block)
    return {name: sorted(rows, key=lambda message: message.id) for name, rows in partitions.items()}
