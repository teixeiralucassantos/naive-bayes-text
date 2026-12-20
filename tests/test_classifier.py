import math

import pytest

from nb_text import NaiveBayesTextClassifier, NotFittedError, Tokenizer

SPAM = [
    "win a free cash prize now",
    "free money claim your prize",
    "congratulations you won a lottery prize",
    "urgent claim free cash today",
    "winner winner claim cash prize",
]
HAM = [
    "lunch meeting at noon tomorrow",
    "please review the attached report",
    "the project meeting moved to friday",
    "can you send the quarterly report",
    "reminder about tomorrow standup meeting",
]
DOCS = SPAM + HAM
LABELS = ["spam"] * len(SPAM) + ["ham"] * len(HAM)


@pytest.fixture
def model():
    return NaiveBayesTextClassifier().fit(DOCS, LABELS)


def test_learns_the_classes(model):
    assert model.classes_ == ["ham", "spam"]


def test_classifies_obvious_spam(model):
    assert model.predict("free cash prize claim now") == "spam"


def test_classifies_obvious_ham(model):
    assert model.predict("meeting report tomorrow") == "ham"


def test_training_accuracy_is_perfect_on_this_separable_corpus(model):
    assert model.score(DOCS, LABELS) == 1.0


def test_probabilities_sum_to_one(model):
    probabilities = model.predict_proba("free prize")
    assert sum(probabilities.values()) == pytest.approx(1.0)


def test_probabilities_are_bounded(model):
    for value in model.predict_proba("free prize").values():
        assert 0.0 <= value <= 1.0


def test_confident_prediction_dominates(model):
    assert model.predict_proba("free cash prize winner")["spam"] > 0.9


def test_long_document_does_not_underflow(model):
    # 2000 tokens would underflow float64 if probabilities were multiplied
    # directly instead of summed in log space.
    long_text = "free cash prize " * 500
    scores = model.log_scores(long_text)
    assert all(math.isfinite(score) for score in scores.values())
    assert model.predict(long_text) == "spam"


def test_unknown_tokens_are_ignored_not_fatal(model):
    # Words absent from training carry no evidence; the prior decides.
    assert model.predict("zzzz qqqq") in model.classes_


def test_empty_input_falls_back_to_the_prior(model):
    probabilities = model.predict_proba("")
    assert probabilities["spam"] == pytest.approx(probabilities["ham"], abs=1e-9)


def test_prior_reflects_class_imbalance():
    imbalanced = NaiveBayesTextClassifier().fit(
        ["a"] * 9 + ["b"], ["common"] * 9 + ["rare"]
    )
    assert imbalanced.predict_proba("unseen")["common"] > 0.8


def test_most_informative_surfaces_real_signal(model):
    tokens = [token for token, _ in model.most_informative("spam", limit=6)]
    assert any(t in tokens for t in ("free", "cash", "prize", "claim"))


def test_most_informative_rejects_unknown_class(model):
    with pytest.raises(KeyError):
        model.most_informative("nonexistent")


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        NaiveBayesTextClassifier().predict("anything")


def test_mismatched_lengths_rejected():
    with pytest.raises(ValueError, match="labels"):
        NaiveBayesTextClassifier().fit(["a", "b"], ["x"])


def test_empty_corpus_rejected():
    with pytest.raises(ValueError, match="empty corpus"):
        NaiveBayesTextClassifier().fit([], [])


def test_zero_alpha_rejected():
    # alpha=0 makes any unseen token drive the posterior to zero.
    with pytest.raises(ValueError, match="alpha"):
        NaiveBayesTextClassifier(alpha=0)


def test_unknown_variant_rejected():
    with pytest.raises(ValueError, match="variant"):
        NaiveBayesTextClassifier(variant="gaussian")


class TestBernoulli:
    def test_presence_only_classification(self):
        model = NaiveBayesTextClassifier(variant="bernoulli").fit(DOCS, LABELS)
        assert model.predict("free prize") == "spam"
        assert model.predict("meeting report") == "ham"

    def test_repetition_does_not_change_the_bernoulli_score(self):
        model = NaiveBayesTextClassifier(variant="bernoulli").fit(DOCS, LABELS)
        once = model.log_scores("free")
        many = model.log_scores("free free free free")
        assert once == pytest.approx(many)

    def test_repetition_does_change_the_multinomial_score(self):
        model = NaiveBayesTextClassifier(variant="multinomial").fit(DOCS, LABELS)
        once = model.log_scores("free")["spam"]
        many = model.log_scores("free free free free")["spam"]
        assert many < once


class TestPersistence:
    def test_round_trip_through_dict(self, model):
        restored = NaiveBayesTextClassifier.from_dict(model.to_dict())
        assert restored.predict("free cash prize") == model.predict("free cash prize")

    def test_round_trip_through_file(self, model, tmp_path):
        path = tmp_path / "model.json"
        model.save(path)
        restored = NaiveBayesTextClassifier.load(path)
        assert restored.classes_ == model.classes_
        assert restored.predict_proba("free prize") == pytest.approx(
            model.predict_proba("free prize")
        )

    def test_saving_before_fit_raises(self, tmp_path):
        with pytest.raises(NotFittedError):
            NaiveBayesTextClassifier().save(tmp_path / "x.json")


class TestCustomTokenizer:
    def test_bigrams_change_the_feature_space(self):
        model = NaiveBayesTextClassifier(
            tokenizer=Tokenizer(ngram_range=(1, 2))
        ).fit(DOCS, LABELS)
        assert any("_" in token for token in model.vocabulary_)
        assert model.predict("free cash prize") == "spam"
