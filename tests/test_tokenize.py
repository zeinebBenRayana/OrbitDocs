from orbitdocs.indexing.tokenize import STOPWORDS, tokenize


def test_lowercases_and_stems():
    assert tokenize("Deployables") == tokenize("deployable")
    assert tokenize("Batteries") == tokenize("battery")


def test_drops_stopwords_but_keeps_requirement_words():
    tokens = tokenize("the CubeSat shall not exceed the mass")
    assert "the" not in tokens
    assert "shall" in tokens and "not" in tokens


def test_keeps_unit_and_form_factor_tokens_whole():
    assert "6u" in tokenize("A 6U CubeSat")
    assert "3u" in tokenize("3U")


def test_hyphenated_compounds_keep_the_whole_and_the_parts():
    tokens = tokenize("P-POD")
    assert "p-pod" in tokens
    assert "pod" in tokens


def test_a_word_split_by_a_line_end_hyphen_is_still_findable():
    assert tokenize("deploy-ment") != []
    assert set(tokenize("deployment")) <= set(tokenize("deploy-ment"))


def test_clause_numbers_stay_whole_and_are_not_split():
    tokens = tokenize("requirement 2.2.5 applies")
    assert "2.2.5" in tokens
    assert "2" not in tokens


def test_trailing_punctuation_is_stripped():
    assert tokenize("kilograms.") == tokenize("kilograms")


def test_empty_and_symbol_only_text():
    assert tokenize("") == []
    assert tokenize("--- ... ///") == []


def test_stopwords_do_not_contain_requirement_modals():
    assert not {"shall", "should", "not", "must"} & STOPWORDS
