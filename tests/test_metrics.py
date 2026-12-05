from ssp import metrics as M


def test_normalize_and_em():
    assert M.normalize("The  Eiffel Tower!") == "eiffel tower"
    assert M.exact_match("the Eiffel tower.", ["Eiffel Tower"]) == 1.0
    assert M.exact_match("It is the Eiffel Tower.", ["Eiffel Tower"]) == 0.0


def test_containment_separates_format_from_content():
    verbose = "Based on the passage, the answer is Denver Broncos."
    s = M.score(verbose, ["Denver Broncos"], "span")
    assert s["em"] == 0.0 and s["contain"] == 1.0 and s["format_only_miss"] == 1.0
    wrong = M.score("Carolina Panthers", ["Denver Broncos"], "span")
    assert wrong["contain"] == 0.0 and wrong["format_only_miss"] == 0.0


def test_containment_whole_word():
    assert M.containment("in 1990s music", ["1990"]) == 0.0
    assert M.containment("in 1990 they won", ["1990"]) == 1.0


def test_token_f1_partial():
    assert 0 < M.token_f1("Denver", ["Denver Broncos"]) < 1


def test_labels():
    labels = ["entailment", "neutral", "contradiction"]
    s = M.score("This is a contradiction, not entailment.", ["contradiction"], "label", labels)
    assert s["em"] == 0.0 and s["contain"] == 1.0
    assert M.score("Contradiction.", ["contradiction"], "label", labels)["em"] == 1.0


def test_strip_thinking_and_refusal():
    out = "<think>\n\n</think>\n\nI don't know."
    s = M.score(out, ["Paris"], "span")
    assert s["refusal"] == 1.0 and s["len_chars"] == len("I don't know.")
