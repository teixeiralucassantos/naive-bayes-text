import pytest

from nb_text.evaluation import (
    accuracy,
    classification_report,
    confusion_matrix,
    format_report,
    macro_f1,
    precision_recall_f1,
    train_test_split,
)

ACTUAL = ["spam", "spam", "ham", "ham", "ham"]
PREDICTED = ["spam", "ham", "ham", "ham", "spam"]


def test_confusion_matrix_counts():
    matrix = confusion_matrix(ACTUAL, PREDICTED)
    assert matrix["spam"]["spam"] == 1
    assert matrix["spam"]["ham"] == 1
    assert matrix["ham"]["ham"] == 2
    assert matrix["ham"]["spam"] == 1


def test_confusion_matrix_length_mismatch():
    with pytest.raises(ValueError):
        confusion_matrix(["a"], ["a", "b"])


def test_accuracy():
    assert accuracy(ACTUAL, PREDICTED) == pytest.approx(3 / 5)


def test_accuracy_on_empty_input_is_zero_not_an_error():
    assert accuracy([], []) == 0.0


def test_precision_recall_f1():
    precision, recall, f1 = precision_recall_f1(ACTUAL, PREDICTED, "spam")
    assert precision == pytest.approx(0.5)
    assert recall == pytest.approx(0.5)
    assert f1 == pytest.approx(0.5)


def test_class_never_predicted_scores_zero_rather_than_raising():
    precision, recall, f1 = precision_recall_f1(["a", "a"], ["b", "b"], "a")
    assert (precision, recall, f1) == (0.0, 0.0, 0.0)


def test_perfect_prediction():
    assert precision_recall_f1(ACTUAL, ACTUAL, "spam") == (1.0, 1.0, 1.0)


def test_classification_report_support_counts_actuals():
    reports = {r.label: r for r in classification_report(ACTUAL, PREDICTED)}
    assert reports["ham"].support == 3
    assert reports["spam"].support == 2


def test_macro_f1_is_the_unweighted_mean():
    assert macro_f1(ACTUAL, PREDICTED) == pytest.approx(
        sum(r.f1 for r in classification_report(ACTUAL, PREDICTED)) / 2
    )


def test_format_report_is_tabular():
    text = format_report(classification_report(ACTUAL, PREDICTED))
    assert "precision" in text and "spam" in text


class TestSplit:
    docs = [f"doc {i}" for i in range(20)]
    labels = ["spam"] * 4 + ["ham"] * 16

    def test_sizes_add_up(self):
        tr, te, ytr, yte = train_test_split(self.docs, self.labels, test_size=0.25)
        assert len(tr) + len(te) == 20
        assert len(ytr) == len(tr) and len(yte) == len(te)

    def test_stratified_split_keeps_the_rare_class_in_both_halves(self):
        _, _, ytr, yte = train_test_split(self.docs, self.labels, test_size=0.25)
        assert "spam" in ytr and "spam" in yte

    def test_split_is_reproducible(self):
        first = train_test_split(self.docs, self.labels, seed=7)
        second = train_test_split(self.docs, self.labels, seed=7)
        assert first == second

    def test_different_seeds_differ(self):
        a = train_test_split(self.docs, self.labels, seed=1)
        b = train_test_split(self.docs, self.labels, seed=2)
        assert a != b

    def test_documents_stay_paired_with_their_labels(self):
        docs = ["spam text", "ham text"] * 10
        labels = ["spam", "ham"] * 10
        tr, te, ytr, yte = train_test_split(docs, labels, test_size=0.3)
        for text, label in list(zip(tr, ytr)) + list(zip(te, yte)):
            assert text.startswith(label)

    def test_invalid_test_size(self):
        with pytest.raises(ValueError, match="test_size"):
            train_test_split(self.docs, self.labels, test_size=1.5)

    def test_length_mismatch(self):
        with pytest.raises(ValueError):
            train_test_split(["a"], ["a", "b"])
