"""Regression: interrogatives must not survive default tokenization."""
from hippo.embedding.tokenizer import EN_STOPWORDS, default_tokenizer


def test_interrogatives_are_stopwords():
    for w in ("what", "who", "whom", "whose", "why", "when", "where", "which", "how"):
        assert w in EN_STOPWORDS


def test_question_tokenizes_to_content_words():
    toks = default_tokenizer("what is the best way to rewrite the database, and how why?")
    for w in ("what", "how", "why"):
        assert w not in toks
    assert "database" in toks
