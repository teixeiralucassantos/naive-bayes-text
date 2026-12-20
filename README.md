# naive-bayes-text

A Naive Bayes text classifier written from scratch — tokeniser, model,
evaluation metrics and corpus splitting — using nothing but the Python
standard library.

## Problem

Spam filtering, topic tagging and sentiment scoring are usually solved by
importing `sklearn` and calling `MultinomialNB`. That works, but it hides the
two details that actually decide whether the classifier behaves: how text is
turned into tokens, and how unseen words are smoothed. This package exposes
both, stays dependency-free, and runs anywhere Python runs.

## What it does

- **Two variants.** `multinomial` counts every occurrence of a token and suits
  longer documents. `bernoulli` only asks whether a token is present, which is
  stronger on short text such as SMS or headlines.
- **Log-space inference.** Scores are summed as logarithms, so a 2000-token
  document does not underflow to zero the way repeated multiplication does.
- **Laplace smoothing** with a configurable `alpha`; `alpha=0` is rejected
  because a single unseen token would otherwise annihilate the posterior.
- **Calibrated probabilities** via the log-sum-exp trick, not just a label.
- **Interpretability.** `most_informative()` ranks tokens by log-odds ratio, so
  you can see *why* a document was classified the way it was.
- **A tokeniser built for this job** — URL and number placeholders, accent
  folding, hashtag/mention handling, n-grams, and a stopword list that keeps
  negations (`not`, `no`) because they flip meaning.
- **Evaluation without numpy** — confusion matrix, per-class precision/recall/F1,
  macro-F1, and a stratified `train_test_split` that keeps a rare class present
  in both halves.
- **JSON persistence** — models save and load as plain JSON, no pickle.

## Install

```bash
pip install -e ".[dev]"
```

Requires Python 3.10+. No runtime dependencies.

## Usage

```python
from nb_text import NaiveBayesTextClassifier

spam = ["win free cash prize now", "claim your free lottery prize",
        "urgent free money today", "congratulations winner claim cash"]
ham  = ["lunch meeting at noon", "please review attached report",
        "project meeting friday", "send the quarterly report"]

clf = NaiveBayesTextClassifier()
clf.fit(spam + ham, ["spam"] * 4 + ["ham"] * 4)

clf.predict("free cash prize claim")        # 'spam'
clf.predict_proba("free cash prize")        # {'ham': 0.0056, 'spam': 0.9944}
clf.most_informative("spam", limit=5)       # [('free', 2.1), ('prize', 1.8), ...]
```

Full train / evaluate cycle:

```python
from nb_text import (NaiveBayesTextClassifier, Tokenizer, classification_report,
                     format_report, macro_f1, train_test_split)

train_x, test_x, train_y, test_y = train_test_split(docs, labels, test_size=0.25)

clf = NaiveBayesTextClassifier(tokenizer=Tokenizer(ngram_range=(1, 2)))
clf.fit(train_x, train_y)

predictions = clf.predict_many(test_x)
print(format_report(classification_report(test_y, predictions)))
print("macro F1:", macro_f1(test_y, predictions))
```

```
class            precision   recall      f1  support
----------------------------------------------------
ham                  1.000    1.000   1.000        2
spam                 1.000    1.000   1.000        2
```

Short text is often better served by the Bernoulli variant, where repeating a
word changes nothing:

```python
bern = NaiveBayesTextClassifier(variant="bernoulli").fit(docs, labels)
bern.log_scores("free") == bern.log_scores("free free free")   # True
```

Save and reload:

```python
clf.save("model.json")
restored = NaiveBayesTextClassifier.load("model.json")
```

## Architecture

| Module          | Responsibility                                                |
| --------------- | ------------------------------------------------------------- |
| `tokenizer.py`  | Text normalisation, token extraction, n-grams, vocabulary with document-frequency filtering. |
| `classifier.py` | Prior and likelihood estimation, log-space scoring, log-odds feature ranking, JSON persistence. |
| `evaluation.py` | Confusion matrix, precision/recall/F1, macro-F1, stratified splitting, report formatting. |

```
src/nb_text/
    __init__.py   tokenizer.py   classifier.py   evaluation.py
tests/
    test_tokenizer.py   test_classifier.py   test_evaluation.py
```

## Tests

```bash
pytest
```

61 tests, including the properties that matter rather than smoke checks:
log-space stability on a 2000-token document, Bernoulli invariance to
repetition against multinomial sensitivity to it, prior behaviour under class
imbalance, stratification keeping a 20% class in both halves, and a round-trip
through JSON producing identical probabilities.

## Known limitations

- **Independence assumption.** Naive Bayes treats tokens as conditionally
  independent, which they are not. It stays competitive on topic and spam
  tasks but loses to sequence models where word order carries the meaning.
- **In-memory and single-threaded.** Counts are plain `Counter` objects; a
  corpus in the millions of documents wants a sparse-matrix implementation.
- **No TF-IDF weighting.** Naive Bayes is a count model by construction; if you
  want weighted features, use a linear classifier instead.
- **Latin-script tokenisation.** The token pattern is `[a-z0-9]+` after accent
  folding, so Chinese, Japanese, Arabic and similar scripts need a different
  tokeniser passed in.
- **Stopword list is English.** Pass your own `stopwords` for other languages.

## License

MIT — see [LICENSE](LICENSE).
