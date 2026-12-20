"""naive-bayes-text: a from-scratch Naive Bayes text classifier.

Pure standard library — no numpy, no scikit-learn. Suitable for spam, topic and
sentiment classification on small to mid-sized corpora, and for reading how the
algorithm actually works.
"""

from .classifier import NaiveBayesTextClassifier, NotFittedError
from .evaluation import (
    ClassReport,
    accuracy,
    classification_report,
    confusion_matrix,
    format_report,
    macro_f1,
    precision_recall_f1,
    train_test_split,
)
from .tokenizer import DEFAULT_STOPWORDS, Tokenizer, build_vocabulary, strip_accents

__version__ = "0.1.0"

__all__ = [
    "ClassReport",
    "DEFAULT_STOPWORDS",
    "NaiveBayesTextClassifier",
    "NotFittedError",
    "Tokenizer",
    "accuracy",
    "build_vocabulary",
    "classification_report",
    "confusion_matrix",
    "format_report",
    "macro_f1",
    "precision_recall_f1",
    "strip_accents",
    "train_test_split",
]
