"""Evaluation metrics and corpus splitting, without external dependencies."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ClassReport:
    label: str
    precision: float
    recall: float
    f1: float
    support: int


def confusion_matrix(
    actual: Sequence[str], predicted: Sequence[str]
) -> dict[str, dict[str, int]]:
    """Nested counts indexed as ``matrix[actual][predicted]``."""
    if len(actual) != len(predicted):
        raise ValueError(f"{len(actual)} actual vs {len(predicted)} predicted")
    labels = sorted(set(actual) | set(predicted))
    matrix = {a: {p: 0 for p in labels} for a in labels}
    for a, p in zip(actual, predicted):
        matrix[a][p] += 1
    return matrix


def accuracy(actual: Sequence[str], predicted: Sequence[str]) -> float:
    if not actual:
        return 0.0
    return sum(a == p for a, p in zip(actual, predicted)) / len(actual)


def precision_recall_f1(
    actual: Sequence[str], predicted: Sequence[str], label: str
) -> tuple[float, float, float]:
    """Per-class precision, recall and F1.

    A class with no predictions scores 0 precision rather than raising, which
    keeps averaged reports usable on imbalanced data.
    """
    true_positive = sum(a == label and p == label for a, p in zip(actual, predicted))
    false_positive = sum(a != label and p == label for a, p in zip(actual, predicted))
    false_negative = sum(a == label and p != label for a, p in zip(actual, predicted))

    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def classification_report(
    actual: Sequence[str], predicted: Sequence[str]
) -> list[ClassReport]:
    """One :class:`ClassReport` per class, ordered by label."""
    reports = []
    for label in sorted(set(actual) | set(predicted)):
        precision, recall, f1 = precision_recall_f1(actual, predicted, label)
        reports.append(
            ClassReport(
                label=label,
                precision=precision,
                recall=recall,
                f1=f1,
                support=sum(a == label for a in actual),
            )
        )
    return reports


def macro_f1(actual: Sequence[str], predicted: Sequence[str]) -> float:
    """Unweighted mean F1 — treats a rare class as seriously as a common one."""
    reports = classification_report(actual, predicted)
    if not reports:
        return 0.0
    return sum(r.f1 for r in reports) / len(reports)


def format_report(reports: Sequence[ClassReport]) -> str:
    """Render a report as an aligned text table."""
    header = f"{'class':<16}{'precision':>10}{'recall':>9}{'f1':>8}{'support':>9}"
    rows = [header, "-" * len(header)]
    for r in reports:
        rows.append(
            f"{r.label:<16}{r.precision:>10.3f}{r.recall:>9.3f}{r.f1:>8.3f}{r.support:>9}"
        )
    return "\n".join(rows)


def train_test_split(
    documents: Sequence[str],
    labels: Sequence[str],
    *,
    test_size: float = 0.25,
    seed: int | None = 42,
    stratify: bool = True,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Split a corpus, keeping class proportions when ``stratify`` is set.

    Stratifying matters for spam-style corpora: a random split of a 5% positive
    class can easily produce a test set with no positives at all.
    """
    if len(documents) != len(labels):
        raise ValueError(f"{len(documents)} documents but {len(labels)} labels")
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be strictly between 0 and 1")

    rng = random.Random(seed)
    indices_by_group: dict[str, list[int]] = {}
    for index, label in enumerate(labels):
        indices_by_group.setdefault(label if stratify else "_all", []).append(index)

    train_idx: list[int] = []
    test_idx: list[int] = []
    for group in sorted(indices_by_group):
        indices = indices_by_group[group][:]
        rng.shuffle(indices)
        cut = int(round(len(indices) * test_size))
        # Never hand back an empty training half for a class that has examples.
        cut = min(cut, len(indices) - 1) if len(indices) > 1 else 0
        test_idx.extend(indices[:cut])
        train_idx.extend(indices[cut:])

    train_idx.sort()
    test_idx.sort()
    return (
        [documents[i] for i in train_idx],
        [documents[i] for i in test_idx],
        [labels[i] for i in train_idx],
        [labels[i] for i in test_idx],
    )
