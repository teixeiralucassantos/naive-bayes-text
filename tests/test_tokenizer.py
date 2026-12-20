import pytest

from nb_text.tokenizer import Tokenizer, build_vocabulary, strip_accents


def test_strip_accents():
    assert strip_accents("ação coração") == "acao coracao"


def test_basic_tokenisation_lowercases_and_drops_punctuation():
    assert Tokenizer(stopwords=None).tokenize("Hello, WORLD!") == ["hello", "world"]


def test_urls_become_a_single_placeholder():
    tokens = Tokenizer(stopwords=None).tokenize("visit http://example.com/x?y=1 now")
    assert tokens == ["visit", "<url>", "now"]


def test_numbers_collapse_to_a_placeholder():
    assert "<num>" in Tokenizer(stopwords=None).tokenize("call 5551234 today")


def test_numbers_kept_verbatim_when_disabled():
    tokens = Tokenizer(stopwords=None, replace_numbers=False).tokenize("call 5551234")
    assert "5551234" in tokens


def test_hashtags_and_mentions_keep_the_word():
    tokens = Tokenizer(stopwords=None).tokenize("#BlackFriday from @shop")
    assert "blackfriday" in tokens and "shop" in tokens


def test_stopwords_removed_by_default():
    assert "the" not in Tokenizer().tokenize("the offer")


def test_negations_survive_stopword_removal():
    # "not" must stay: it flips the meaning of the surrounding text.
    assert "not" in Tokenizer().tokenize("this is not good")


def test_min_length_filter():
    assert Tokenizer(stopwords=None, min_length=4).tokenize("a ab abc abcd") == ["abcd"]


def test_bigrams_are_appended_to_unigrams():
    tokens = Tokenizer(stopwords=None, ngram_range=(1, 2)).tokenize("free money now")
    assert "free" in tokens
    assert "free_money" in tokens and "money_now" in tokens


def test_bigrams_only():
    tokens = Tokenizer(stopwords=None, ngram_range=(2, 2)).tokenize("free money now")
    assert tokens == ["free_money", "money_now"]


def test_invalid_ngram_range_rejected():
    with pytest.raises(ValueError, match="ngram_range"):
        Tokenizer(ngram_range=(2, 1))


def test_empty_text():
    assert Tokenizer().tokenize("") == []


class TestVocabulary:
    docs = [["a", "b", "c"], ["a", "b"], ["a"]]

    def test_indices_are_contiguous(self):
        vocab = build_vocabulary(self.docs)
        assert sorted(vocab.values()) == list(range(len(vocab)))

    def test_min_df_drops_rare_tokens(self):
        vocab = build_vocabulary(self.docs, min_df=2)
        assert set(vocab) == {"a", "b"}

    def test_max_df_drops_ubiquitous_tokens(self):
        # "a" is in every document, so it carries no discriminative signal.
        vocab = build_vocabulary(self.docs, max_df_ratio=0.9)
        assert "a" not in vocab

    def test_max_features_keeps_the_most_frequent(self):
        vocab = build_vocabulary(self.docs, max_features=1)
        assert set(vocab) == {"a"}

    def test_empty_corpus(self):
        assert build_vocabulary([]) == {}

    def test_deterministic_across_calls(self):
        assert build_vocabulary(self.docs) == build_vocabulary(self.docs)
