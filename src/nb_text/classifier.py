"""Multinomial and Bernoulli Naive Bayes for text, implemented from scratch.

Everything runs in log space: a 200-word document multiplies 200 probabilities,
which underflows float64 almost immediately if done directly.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from .tokenizer import Tokenizer

Variant = Literal["multinomial", "bernoulli"]


class NotFittedError(RuntimeError):
    """Raised when prediction is attempted before :meth:`fit`."""


class NaiveBayesTextClassifier:
    """Naive Bayes text classifier with Laplace smoothing.

    ``multinomial`` counts every occurrence of a token and suits longer
    documents; ``bernoulli`` only asks whether a token is present, which is
    stronger on short texts such as SMS or headlines.

    >>> clf = NaiveBayesTextClassifier()
    >>> clf.fit(["win cash now", "free prize", "meeting at noon", "lunch plan"],
    ...         ["spam", "spam", "ham", "ham"])
    >>> clf.predict("free cash")
    'spam'
    """

    def __init__(
        self,
        *,
        variant: Variant = "multinomial",
        alpha: float = 1.0,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive; 0 makes unseen tokens fatal")
        if variant not in ("multinomial", "bernoulli"):
            raise ValueError(f"unknown variant: {variant}")

        self.variant: Variant = variant
        self.alpha = alpha
        self.tokenizer = tokenizer or Tokenizer()

        self.classes_: list[str] = []
        self.vocabulary_: set[str] = set()
        self._log_prior: dict[str, float] = {}
        self._token_counts: dict[str, Counter[str]] = {}
        self._class_totals: dict[str, int] = {}
        self._class_docs: dict[str, int] = {}
        self._fitted = False

    # -- training ----------------------------------------------------------

    def fit(self, documents: Sequence[str], labels: Sequence[str]) -> "NaiveBayesTextClassifier":
        """Estimate priors and per-class token likelihoods."""
        if len(documents) != len(labels):
            raise ValueError(f"{len(documents)} documents but {len(labels)} labels")
        if not documents:
            raise ValueError("cannot fit on an empty corpus")

        token_counts: dict[str, Counter[str]] = defaultdict(Counter)
        class_docs: Counter[str] = Counter()
        vocabulary: set[str] = set()

        for text, label in zip(documents, labels):
            tokens = self.tokenizer.tokenize(text)
            if self.variant == "bernoulli":
                tokens = list(dict.fromkeys(tokens))  # presence only, order kept
            class_docs[label] += 1
            token_counts[label].update(tokens)
            vocabulary.update(tokens)

        total_docs = len(documents)
        self.classes_ = sorted(class_docs)
        self.vocabulary_ = vocabulary
        self._token_counts = dict(token_counts)
        self._class_docs = dict(class_docs)
        self._class_totals = {
            label: sum(counts.values()) for label, counts in token_counts.items()
        }
        self._log_prior = {
            label: math.log(count / total_docs) for label, count in class_docs.items()
        }
        self._fitted = True
        return self

    # -- inference ---------------------------------------------------------

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise NotFittedError("call fit() before predicting")

    def _log_likelihood(self, token: str, label: str) -> float:
        """Smoothed log P(token | label)."""
        counts = self._token_counts.get(label, Counter())
        vocabulary_size = len(self.vocabulary_)

        if self.variant == "multinomial":
            numerator = counts.get(token, 0) + self.alpha
            denominator = self._class_totals.get(label, 0) + self.alpha * vocabulary_size
        else:
            numerator = counts.get(token, 0) + self.alpha
            denominator = self._class_docs.get(label, 0) + 2 * self.alpha
        return math.log(numerator / denominator)

    def log_scores(self, text: str) -> dict[str, float]:
        """Unnormalised log posterior per class."""
        self._check_fitted()
        tokens = [t for t in self.tokenizer.tokenize(text) if t in self.vocabulary_]
        if self.variant == "bernoulli":
            tokens = list(dict.fromkeys(tokens))

        scores: dict[str, float] = {}
        for label in self.classes_:
            score = self._log_prior[label]
            for token in tokens:
                score += self._log_likelihood(token, label)
            scores[label] = score
        return scores

    def predict_proba(self, text: str) -> dict[str, float]:
        """Posterior probabilities, normalised with the log-sum-exp trick."""
        scores = self.log_scores(text)
        highest = max(scores.values())
        exponentiated = {label: math.exp(score - highest) for label, score in scores.items()}
        total = sum(exponentiated.values())
        return {label: value / total for label, value in exponentiated.items()}

    def predict(self, text: str) -> str:
        """Most probable class for ``text``."""
        scores = self.log_scores(text)
        return max(scores, key=lambda label: scores[label])

    def predict_many(self, documents: Sequence[str]) -> list[str]:
        return [self.predict(text) for text in documents]

    def score(self, documents: Sequence[str], labels: Sequence[str]) -> float:
        """Plain accuracy on a labelled set."""
        if not documents:
            return 0.0
        predicted = self.predict_many(documents)
        correct = sum(p == a for p, a in zip(predicted, labels))
        return correct / len(documents)

    # -- interpretability ---------------------------------------------------

    def most_informative(self, label: str, limit: int = 20) -> list[tuple[str, float]]:
        """Tokens that most raise the odds of ``label`` against the rest.

        The score is a log-odds ratio, so it is comparable across tokens of very
        different raw frequency.
        """
        self._check_fitted()
        if label not in self.classes_:
            raise KeyError(f"unknown class: {label!r}")
        others = [c for c in self.classes_ if c != label]
        if not others:
            return []

        ranked: list[tuple[str, float]] = []
        for token in self.vocabulary_:
            target = self._log_likelihood(token, label)
            rival = max(self._log_likelihood(token, other) for other in others)
            ranked.append((token, target - rival))

        ranked.sort(key=lambda pair: pair[1], reverse=True)
        return ranked[:limit]

    # -- persistence --------------------------------------------------------

    def to_dict(self) -> dict:
        self._check_fitted()
        return {
            "variant": self.variant,
            "alpha": self.alpha,
            "classes": self.classes_,
            "vocabulary": sorted(self.vocabulary_),
            "log_prior": self._log_prior,
            "token_counts": {k: dict(v) for k, v in self._token_counts.items()},
            "class_totals": self._class_totals,
            "class_docs": self._class_docs,
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def from_dict(cls, payload: dict, *, tokenizer: Tokenizer | None = None):
        model = cls(variant=payload["variant"], alpha=payload["alpha"], tokenizer=tokenizer)
        model.classes_ = list(payload["classes"])
        model.vocabulary_ = set(payload["vocabulary"])
        model._log_prior = dict(payload["log_prior"])
        model._token_counts = {k: Counter(v) for k, v in payload["token_counts"].items()}
        model._class_totals = dict(payload["class_totals"])
        model._class_docs = dict(payload["class_docs"])
        model._fitted = True
        return model

    @classmethod
    def load(cls, path: str | Path, *, tokenizer: Tokenizer | None = None):
        return cls.from_dict(
            json.loads(Path(path).read_text(encoding="utf-8")), tokenizer=tokenizer
        )
