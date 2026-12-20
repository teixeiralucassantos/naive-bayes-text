"""Tokenisation and vocabulary construction for text classification."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"[@#]\w+")
_NUMBER = re.compile(r"^\d+$")

# Deliberately small: negations and intensifiers are discriminative for
# sentiment and spam, so words like "not" and "very" are kept.
DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    """a an and are as at be been by for from has have he her his in is it its
    of on or that the their them they this to was were will with you your""".split()
)


def strip_accents(text: str) -> str:
    """Remove combining marks: 'ação' -> 'acao'."""
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


class Tokenizer:
    """Turn raw text into a normalised token list.

    >>> Tokenizer().tokenize("Free MONEY!! visit http://x.co now")
    ['free', 'money', '<url>', 'visit', 'now']
    """

    def __init__(
        self,
        *,
        lowercase: bool = True,
        remove_accents: bool = True,
        stopwords: Iterable[str] | None = DEFAULT_STOPWORDS,
        min_length: int = 2,
        replace_urls: bool = True,
        replace_numbers: bool = True,
        ngram_range: tuple[int, int] = (1, 1),
    ) -> None:
        if ngram_range[0] < 1 or ngram_range[1] < ngram_range[0]:
            raise ValueError(f"invalid ngram_range: {ngram_range}")
        self.lowercase = lowercase
        self.remove_accents = remove_accents
        self.stopwords = frozenset(stopwords or ())
        self.min_length = min_length
        self.replace_urls = replace_urls
        self.replace_numbers = replace_numbers
        self.ngram_range = ngram_range

    def tokenize(self, text: str) -> list[str]:
        """Normalise and split ``text``, then expand to the configured n-grams."""
        if not text:
            return []

        working = text
        if self.replace_urls:
            working = _URL.sub(" \x00url\x00 ", working)
        working = _MENTION.sub(lambda m: " " + m.group(0)[1:] + " ", working)

        if self.lowercase:
            working = working.lower()
        if self.remove_accents:
            working = strip_accents(working)

        raw = _TOKEN.findall(working.replace("\x00url\x00", "qqurlqq"))

        unigrams: list[str] = []
        for token in raw:
            if token == "qqurlqq":
                unigrams.append("<url>")
                continue
            if self.replace_numbers and _NUMBER.match(token):
                unigrams.append("<num>")
                continue
            if len(token) < self.min_length:
                continue
            if token in self.stopwords:
                continue
            unigrams.append(token)

        return self._expand_ngrams(unigrams)

    def _expand_ngrams(self, tokens: Sequence[str]) -> list[str]:
        low, high = self.ngram_range
        if (low, high) == (1, 1):
            return list(tokens)

        out: list[str] = []
        for n in range(low, high + 1):
            if n == 1:
                out.extend(tokens)
                continue
            for i in range(len(tokens) - n + 1):
                out.append("_".join(tokens[i : i + n]))
        return out


def build_vocabulary(
    documents: Iterable[Sequence[str]],
    *,
    min_df: int = 1,
    max_df_ratio: float = 1.0,
    max_features: int | None = None,
) -> dict[str, int]:
    """Map tokens to column indices, filtered by document frequency.

    ``min_df`` drops rare tokens (usually noise); ``max_df_ratio`` drops tokens
    that appear in nearly every document (they carry no signal).
    """
    documents = [list(doc) for doc in documents]
    total = len(documents)
    if total == 0:
        return {}

    document_frequency: Counter[str] = Counter()
    for doc in documents:
        document_frequency.update(set(doc))

    ceiling = max_df_ratio * total
    kept = [
        (token, count)
        for token, count in document_frequency.items()
        if count >= min_df and count <= ceiling
    ]
    # Sort by frequency then alphabetically so the mapping is deterministic.
    kept.sort(key=lambda pair: (-pair[1], pair[0]))
    if max_features is not None:
        kept = kept[:max_features]

    return {token: index for index, token in enumerate(sorted(token for token, _ in kept))}
